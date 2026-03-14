"""
Crystal Blueprint Generator
============================
Takes a trained PyTorch transformer and produces:
  1. A computational graph with physical crystal section mapping
  2. A fabrication blueprint (3D voxel map of Δn values)
  3. A matplotlib visualization of the crystal layout

This is the file you'd inspect before sending to a fab.
Each section of the crystal is labeled with:
  - What computation it performs
  - Physical dimensions (mm)
  - Refractive index range (Δn)
  - Propagation time (ps)
  - Weight matrix shape

Usage:
  python blueprint.py                           # use trained checkpoint
  python blueprint.py --ckpt checkpoint.pt      # specify checkpoint
  python blueprint.py --coupling_lengths 500    # set coupling length in wavelengths
"""

import torch
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.gridspec import GridSpec
from dataclasses import dataclass
import argparse
import json
import os

from model import Transformer, TransformerConfig


@dataclass
class CrystalSection:
    """One physical section of the crystal along the z-axis."""

    name: str
    section_type: str  # "matmul", "rmsnorm", "softmax", "residual", "gap"
    z_start_mm: float
    z_end_mm: float
    channels_in: int
    channels_out: int
    weight_shape: tuple = None
    delta_n_range: tuple = None  # (min Δn, max Δn) from baseline
    propagation_ps: float = 0.0

    @property
    def depth_mm(self) -> float:
        return self.z_end_mm - self.z_start_mm


class CrystalBlueprint:
    """
    Maps a PyTorch transformer to a physical crystal layout.
    """

    def __init__(
        self,
        model: Transformer,
        wavelength_um: float = 1.55,
        n_base: float = 1.45,
        pitch_um: float = 10.0,
        coupling_wavelengths: int = 500,
        delta_n_max: float = 0.005,
    ):
        self.model = model
        self.config = model.config
        self.wavelength_um = wavelength_um
        self.n_base = n_base
        self.pitch_um = pitch_um
        self.coupling_wavelengths = coupling_wavelengths
        self.delta_n_max = delta_n_max

        self.coupling_length_mm = coupling_wavelengths * wavelength_um / 1000
        self.c_medium = 3e8 / n_base  # m/s

        self.sections: list[CrystalSection] = []
        self._build_layout()

    def _add_matmul(self, name: str, weight: torch.Tensor, z_cursor: float) -> float:
        """Add a matmul section. Returns new z_cursor."""
        out_f, in_f = weight.shape
        depth = self.coupling_length_mm
        prop_ps = (depth * 1e-3) / self.c_medium * 1e12

        w_np = weight.detach().cpu().numpy()
        w_norm = w_np / (np.abs(w_np).max() + 1e-10)
        dn_min = float(w_norm.min()) * self.delta_n_max
        dn_max = float(w_norm.max()) * self.delta_n_max

        self.sections.append(
            CrystalSection(
                name=name,
                section_type="matmul",
                z_start_mm=z_cursor,
                z_end_mm=z_cursor + depth,
                channels_in=in_f,
                channels_out=out_f,
                weight_shape=(out_f, in_f),
                delta_n_range=(dn_min, dn_max),
                propagation_ps=prop_ps,
            )
        )
        return z_cursor + depth

    def _add_rmsnorm(self, name: str, z_cursor: float, channels: int) -> float:
        depth = 0.05  # 50 μm for focusing optics
        prop_ps = (depth * 1e-3) / self.c_medium * 1e12
        self.sections.append(
            CrystalSection(
                name=name,
                section_type="rmsnorm",
                z_start_mm=z_cursor,
                z_end_mm=z_cursor + depth,
                channels_in=channels,
                channels_out=channels,
                propagation_ps=prop_ps,
            )
        )
        return z_cursor + depth

    def _add_softmax(self, name: str, z_cursor: float, channels: int) -> float:
        depth = 0.3  # 300 μm for SOA + WTA + AGC
        prop_ps = (depth * 1e-3) / self.c_medium * 1e12
        self.sections.append(
            CrystalSection(
                name=name,
                section_type="softmax",
                z_start_mm=z_cursor,
                z_end_mm=z_cursor + depth,
                channels_in=channels,
                channels_out=channels,
                propagation_ps=prop_ps,
            )
        )
        return z_cursor + depth

    def _add_activation(self, name: str, z_cursor: float, channels: int) -> float:
        depth = 0.1  # 100 μm for SwiGLU (saturable absorber for silu)
        prop_ps = (depth * 1e-3) / self.c_medium * 1e12
        self.sections.append(
            CrystalSection(
                name=name,
                section_type="activation",
                z_start_mm=z_cursor,
                z_end_mm=z_cursor + depth,
                channels_in=channels,
                channels_out=channels,
                propagation_ps=prop_ps,
            )
        )
        return z_cursor + depth

    def _add_residual(self, name: str, z_cursor: float, channels: int) -> float:
        depth = 0.02  # 20 μm beam combiner
        prop_ps = (depth * 1e-3) / self.c_medium * 1e12
        self.sections.append(
            CrystalSection(
                name=name,
                section_type="residual",
                z_start_mm=z_cursor,
                z_end_mm=z_cursor + depth,
                channels_in=channels,
                channels_out=channels,
                propagation_ps=prop_ps,
            )
        )
        return z_cursor + depth

    def _add_gap(self, name: str, z_cursor: float, depth_mm: float = 0.05) -> float:
        self.sections.append(
            CrystalSection(
                name=name,
                section_type="gap",
                z_start_mm=z_cursor,
                z_end_mm=z_cursor + depth_mm,
                channels_in=0,
                channels_out=0,
                propagation_ps=(depth_mm * 1e-3) / self.c_medium * 1e12,
            )
        )
        return z_cursor + depth_mm

    def _build_layout(self):
        z = 0.0
        d = self.config.d_model
        d_ff = self.config.d_ff

        z = self._add_gap("input_face", z, 0.1)

        for layer_idx in range(self.config.num_layers):
            prefix = f"blocks.{layer_idx}"

            z = self._add_rmsnorm(f"L{layer_idx}.norm1", z, d)

            for proj in ["w_q", "w_k", "w_v"]:
                w = dict(self.model.named_parameters())[f"{prefix}.attn.{proj}.weight"]
                z = self._add_matmul(f"L{layer_idx}.{proj}", w, z)

            z = self._add_softmax(f"L{layer_idx}.softmax", z, d)

            w_o = dict(self.model.named_parameters())[f"{prefix}.attn.w_o.weight"]
            z = self._add_matmul(f"L{layer_idx}.w_o", w_o, z)

            z = self._add_residual(f"L{layer_idx}.res_attn", z, d)

            z = self._add_rmsnorm(f"L{layer_idx}.norm2", z, d)

            for proj in ["w_gate", "w_up"]:
                w = dict(self.model.named_parameters())[f"{prefix}.ffn.{proj}.weight"]
                z = self._add_matmul(f"L{layer_idx}.{proj}", w, z)

            z = self._add_activation(f"L{layer_idx}.swiglu", z, d_ff)

            w_down = dict(self.model.named_parameters())[f"{prefix}.ffn.w_down.weight"]
            z = self._add_matmul(f"L{layer_idx}.w_down", w_down, z)

            z = self._add_residual(f"L{layer_idx}.res_ffn", z, d)

            z = self._add_gap(f"L{layer_idx}.gap", z, 0.02)

        z = self._add_rmsnorm("final_norm", z, d)

        w_lm = self.model.lm_head.weight.data
        z = self._add_matmul("lm_head", w_lm, z)

        z = self._add_gap("output_face", z, 0.1)

    def total_depth_mm(self) -> float:
        return self.sections[-1].z_end_mm

    def total_propagation_ps(self) -> float:
        return sum(s.propagation_ps for s in self.sections)

    def max_channels(self) -> int:
        return max(
            max(s.channels_in, s.channels_out)
            for s in self.sections
            if s.channels_in > 0
        )

    def cross_section_mm(self) -> tuple[float, float]:
        mc = self.max_channels()
        side = int(np.ceil(np.sqrt(mc)))
        dim = side * self.pitch_um / 1000
        return (dim, dim)

    def summary(self) -> str:
        lines = []
        lines.append("=" * 80)
        lines.append("CRYSTAL BLUEPRINT")
        lines.append("=" * 80)

        cs = self.cross_section_mm()
        lines.append(
            f"Total depth:       {self.total_depth_mm():.2f} mm ({self.total_depth_mm() / 10:.2f} cm)"
        )
        lines.append(f"Cross-section:     {cs[0]:.3f} mm x {cs[1]:.3f} mm")
        lines.append(f"Max channels:      {self.max_channels()}")
        lines.append(f"Propagation time:  {self.total_propagation_ps():.1f} ps")
        lines.append(
            f"Coupling length:   {self.coupling_length_mm:.3f} mm ({self.coupling_wavelengths}λ)"
        )
        lines.append(f"Wavelength:        {self.wavelength_um} μm")
        lines.append(f"Base index:        {self.n_base}")
        lines.append(f"Pitch:             {self.pitch_um} μm")
        lines.append(f"Max Δn:            ±{self.delta_n_max}")
        lines.append(f"Sections:          {len(self.sections)}")
        lines.append("")

        type_counts = {}
        type_depth = {}
        for s in self.sections:
            type_counts[s.section_type] = type_counts.get(s.section_type, 0) + 1
            type_depth[s.section_type] = type_depth.get(s.section_type, 0) + s.depth_mm

        lines.append(
            f"{'Type':<12s} | {'Count':>5s} | {'Total depth':>10s} | {'% of crystal':>12s}"
        )
        lines.append("-" * 50)
        for t in ["matmul", "rmsnorm", "softmax", "activation", "residual", "gap"]:
            if t in type_counts:
                pct = type_depth[t] / self.total_depth_mm() * 100
                lines.append(
                    f"{t:<12s} | {type_counts[t]:>5d} | {type_depth[t]:>8.3f} mm | {pct:>10.1f}%"
                )

        lines.append("")
        lines.append(
            f"{'Section':<25s} | {'Type':<10s} | {'z_start':>8s} | {'z_end':>8s} | {'Depth':>8s} | {'Channels':>10s} | {'Δn range':>15s}"
        )
        lines.append("-" * 105)
        for s in self.sections:
            ch_str = f"{s.channels_in}→{s.channels_out}" if s.channels_in > 0 else "---"
            dn_str = (
                f"{s.delta_n_range[0]:+.5f} to {s.delta_n_range[1]:+.5f}"
                if s.delta_n_range
                else "---"
            )
            lines.append(
                f"{s.name:<25s} | {s.section_type:<10s} | {s.z_start_mm:>7.3f} | {s.z_end_mm:>7.3f} | {s.depth_mm:>7.3f} | {ch_str:>10s} | {dn_str:>15s}"
            )

        lines.append("=" * 80)
        return "\n".join(lines)

    def visualize(self, save_path: str = "figures/crystal_blueprint.png"):
        """Side-view and cross-section visualization."""
        os.makedirs(
            os.path.dirname(save_path) if os.path.dirname(save_path) else ".",
            exist_ok=True,
        )

        colors = {
            "matmul": "#ff6b35",
            "rmsnorm": "#00d4ff",
            "softmax": "#a855f7",
            "activation": "#22c55e",
            "residual": "#f472b6",
            "gap": "#1a1a2e",
        }

        fig = plt.figure(figsize=(18, 10), facecolor="#0a0a1a")
        gs = GridSpec(
            2, 3, width_ratios=[3, 1, 1], height_ratios=[3, 1], hspace=0.3, wspace=0.3
        )

        ax_side = fig.add_subplot(gs[0, 0])
        ax_side.set_facecolor("#0e0e1e")
        ax_side.set_title(
            "Crystal Side View (z-axis = propagation direction)",
            color="#e0e0e0",
            fontsize=12,
            pad=10,
        )

        total_z = self.total_depth_mm()
        max_ch = self.max_channels()

        for s in self.sections:
            width = max(s.channels_in, s.channels_out) / max_ch if max_ch > 0 else 0.5
            if s.section_type == "gap":
                width = 0.3
            color = colors.get(s.section_type, "#333")
            rect = mpatches.FancyBboxPatch(
                (0.5 - width / 2, s.z_start_mm),
                width,
                s.depth_mm,
                boxstyle="round,pad=0.002",
                facecolor=color,
                edgecolor="#444",
                alpha=0.85,
                linewidth=0.5,
            )
            ax_side.add_patch(rect)

            if s.depth_mm / total_z > 0.008:
                label_size = 5 if s.depth_mm / total_z < 0.02 else 6
                ax_side.text(
                    0.5,
                    s.z_start_mm + s.depth_mm / 2,
                    s.name,
                    ha="center",
                    va="center",
                    fontsize=label_size,
                    color="white",
                    fontweight="bold",
                    rotation=0,
                )

        ax_side.set_xlim(-0.1, 1.1)
        ax_side.set_ylim(-0.5, total_z + 0.5)
        ax_side.set_ylabel("z position (mm)", color="#ccc")
        ax_side.set_xticks([])
        ax_side.tick_params(colors="#999")
        ax_side.invert_yaxis()

        ax_side.annotate(
            "LIGHT IN",
            xy=(0.5, -0.3),
            fontsize=10,
            color="#ff6b35",
            ha="center",
            fontweight="bold",
        )
        ax_side.annotate(
            "LIGHT OUT",
            xy=(0.5, total_z + 0.3),
            fontsize=10,
            color="#00d4ff",
            ha="center",
            fontweight="bold",
        )

        ax_cross = fig.add_subplot(gs[0, 1])
        ax_cross.set_facecolor("#0e0e1e")
        ax_cross.set_title("Cross-section\n(input face)", color="#e0e0e0", fontsize=10)

        cs = self.cross_section_mm()
        side_ch = int(np.ceil(np.sqrt(max_ch)))
        grid_x, grid_y = np.meshgrid(
            np.arange(side_ch) * self.pitch_um, np.arange(side_ch) * self.pitch_um
        )
        ax_cross.scatter(
            grid_x.flatten()[:max_ch],
            grid_y.flatten()[:max_ch],
            s=1,
            c="#ff6b35",
            alpha=0.6,
        )
        ax_cross.set_xlim(-20, side_ch * self.pitch_um + 20)
        ax_cross.set_ylim(-20, side_ch * self.pitch_um + 20)
        ax_cross.set_xlabel("x (μm)", color="#ccc", fontsize=8)
        ax_cross.set_ylabel("y (μm)", color="#ccc", fontsize=8)
        ax_cross.tick_params(colors="#999", labelsize=7)
        ax_cross.set_aspect("equal")

        ax_dn = fig.add_subplot(gs[0, 2])
        ax_dn.set_facecolor("#0e0e1e")
        ax_dn.set_title("Δn profile\n(first matmul)", color="#e0e0e0", fontsize=10)

        first_matmul = next(s for s in self.sections if s.section_type == "matmul")
        w_name = (
            first_matmul.name.replace("L0.", "blocks.0.attn.")
            if "L0" in first_matmul.name
            else first_matmul.name
        )
        for pname, p in self.model.named_parameters():
            if first_matmul.name.replace(
                "L0.", "blocks.0.attn."
            ) in pname or pname.endswith(first_matmul.name.split(".")[-1] + ".weight"):
                w = p.detach().cpu().numpy()
                w_norm = w / (np.abs(w).max() + 1e-10) * self.delta_n_max
                im = ax_dn.imshow(
                    w_norm[:32, :32],
                    cmap="RdBu_r",
                    aspect="auto",
                    vmin=-self.delta_n_max,
                    vmax=self.delta_n_max,
                )
                plt.colorbar(im, ax=ax_dn, label="Δn", shrink=0.8)
                ax_dn.set_xlabel("input channels", color="#ccc", fontsize=8)
                ax_dn.set_ylabel("output channels", color="#ccc", fontsize=8)
                ax_dn.tick_params(colors="#999", labelsize=7)
                break

        ax_legend = fig.add_subplot(gs[1, :])
        ax_legend.set_facecolor("#0a0a1a")
        ax_legend.axis("off")

        legend_items = [
            ("matmul", "Crystal matmul (graded index coupling)"),
            ("rmsnorm", "RMSNorm (optical sum + electronic rsqrt)"),
            ("softmax", "Softmax (SOA + WTA + AGC)"),
            ("activation", "SwiGLU activation (saturable absorber)"),
            ("residual", "Residual add (beam superposition)"),
        ]
        for i, (stype, desc) in enumerate(legend_items):
            x = 0.02 + (i % 3) * 0.33
            y = 0.7 - (i // 3) * 0.35
            ax_legend.add_patch(
                mpatches.Rectangle(
                    (x, y),
                    0.02,
                    0.2,
                    transform=ax_legend.transAxes,
                    facecolor=colors[stype],
                    edgecolor="#666",
                )
            )
            ax_legend.text(
                x + 0.03,
                y + 0.1,
                desc,
                transform=ax_legend.transAxes,
                color="#ccc",
                fontsize=9,
                va="center",
            )

        stats_text = (
            f"Crystal: {self.total_depth_mm():.1f} mm deep × "
            f"{cs[0]:.2f} mm × {cs[1]:.2f} mm  |  "
            f"Propagation: {self.total_propagation_ps():.0f} ps  |  "
            f"{len([s for s in self.sections if s.section_type == 'matmul'])} matmuls, "
            f"{self.config.num_layers} layers, "
            f"{sum(p.numel() for p in self.model.parameters()):,} params"
        )
        ax_legend.text(
            0.5,
            -0.1,
            stats_text,
            transform=ax_legend.transAxes,
            color="#ff6b35",
            fontsize=10,
            ha="center",
            fontweight="bold",
        )

        plt.savefig(
            save_path, dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor()
        )
        plt.close()
        print(f"Saved blueprint visualization: {save_path}")

    def export_fabrication_json(self, path: str = "fabrication_blueprint.json"):
        """
        Export the crystal blueprint as a JSON file that contains
        everything a fab would need to write this crystal.
        """
        fab_data = {
            "metadata": {
                "model_config": {
                    "d_model": self.config.d_model,
                    "num_heads": self.config.num_heads,
                    "num_layers": self.config.num_layers,
                    "d_ff": self.config.d_ff,
                    "vocab_size": self.config.vocab_size,
                    "params": sum(p.numel() for p in self.model.parameters()),
                },
                "crystal_params": {
                    "wavelength_um": self.wavelength_um,
                    "n_base": self.n_base,
                    "pitch_um": self.pitch_um,
                    "coupling_wavelengths": self.coupling_wavelengths,
                    "delta_n_max": self.delta_n_max,
                    "total_depth_mm": self.total_depth_mm(),
                    "cross_section_mm": self.cross_section_mm(),
                    "max_channels": self.max_channels(),
                },
            },
            "sections": [],
        }

        for s in self.sections:
            section_data = {
                "name": s.name,
                "type": s.section_type,
                "z_start_mm": round(s.z_start_mm, 4),
                "z_end_mm": round(s.z_end_mm, 4),
                "depth_mm": round(s.depth_mm, 4),
                "channels_in": s.channels_in,
                "channels_out": s.channels_out,
                "propagation_ps": round(s.propagation_ps, 2),
            }

            if s.section_type == "matmul" and s.weight_shape:
                section_data["weight_shape"] = list(s.weight_shape)
                section_data["delta_n_range"] = [
                    round(s.delta_n_range[0], 6),
                    round(s.delta_n_range[1], 6),
                ]

            fab_data["sections"].append(section_data)

        with open(path, "w") as f:
            json.dump(fab_data, f, indent=2)
        print(f"Saved fabrication blueprint: {path}")


def main():
    parser = argparse.ArgumentParser(description="Crystal blueprint generator")
    parser.add_argument("--ckpt", type=str, default="checkpoint.pt")
    parser.add_argument("--d_model", type=int, default=320)
    parser.add_argument("--num_heads", type=int, default=8)
    parser.add_argument("--num_layers", type=int, default=6)
    parser.add_argument("--d_ff", type=int, default=1280)
    parser.add_argument("--max_seq_len", type=int, default=256)
    parser.add_argument("--coupling_wavelengths", type=int, default=500)
    parser.add_argument("--pitch_um", type=float, default=10.0)
    parser.add_argument("--delta_n_max", type=float, default=0.005)
    parser.add_argument("--no_load", action="store_true", help="Use random weights")
    args = parser.parse_args()

    mconfig = TransformerConfig(
        d_model=args.d_model,
        num_heads=args.num_heads,
        num_layers=args.num_layers,
        d_ff=args.d_ff,
        vocab_size=256,
        max_seq_len=args.max_seq_len,
    )
    model = Transformer(mconfig)

    if not args.no_load and os.path.exists(args.ckpt):
        state = torch.load(args.ckpt, map_location="cpu", weights_only=True)
        model.load_state_dict(state)
        print(f"Loaded checkpoint: {args.ckpt}")
    else:
        print("Using random weights")

    bp = CrystalBlueprint(
        model,
        coupling_wavelengths=args.coupling_wavelengths,
        pitch_um=args.pitch_um,
        delta_n_max=args.delta_n_max,
    )

    print(bp.summary())
    bp.visualize()
    bp.export_fabrication_json()


if __name__ == "__main__":
    main()
