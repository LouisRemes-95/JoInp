import argparse
import re
from pathlib import Path
from typing import NoReturn

from rich.console import Console
from rich.panel import Panel
from rich.traceback import install
from rich_argparse import RichHelpFormatter

from joinp.config import load_case
from joinp.convert import convert
from joinp.errors import UserError

install(show_locals=True)

console = Console()


class RichArgumentParser(argparse.ArgumentParser):
    def error(self, message: str) -> NoReturn:
        console.print(f"[bold red]✖ Argument error:[/bold red] {message}\n")
        self.print_help()
        raise SystemExit(2)


def build_parser() -> RichArgumentParser:
    parser = RichArgumentParser(
        prog="joinp",
        description="Cohesive Abaqus model generation.",
        formatter_class=RichHelpFormatter,
        allow_abbrev=False,
    )

    inputs = parser.add_argument_group("Input files")

    inputs.add_argument(
        "input_path",
        type=Path,
        help="Path to the input tetrahedral mesh (.mesh)",
    )

    inputs.add_argument(
        "config_path",
        type=Path,
        help="Path to the simulation configuration (.yaml)",
    )

    outputs = parser.add_argument_group("Output options")

    outputs.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Output directory (default: input mesh directory)",
    )

    outputs.add_argument(
        "--output-name",
        type=str,
        default=None,
        help="Output base name (default: input mesh stem)",
    )

    parser.add_argument(
        "-v",
        "--verbose",
        action="store_true",
        default=False,
        help="Display detailed simulation preparation information",
    )

    return parser


def main() -> int:
    parser = build_parser()

    console.print(
        Panel(
            "[bold]JoInp[/bold]\nCohesive Abaqus model generation",
            border_style="cyan",
            expand=False,
        )
    )

    args = parser.parse_args()

    try:
        input_path = args.input_path.resolve()
        config_path = args.config_path.resolve()

        if not input_path.is_file():
            raise UserError(f"Input mesh not found: {input_path}")

        if input_path.suffix.lower() != ".mesh":
            raise UserError("Input file must have a .mesh extension.")

        if not config_path.is_file():
            raise UserError(f"Configuration file not found: {config_path}")

        output_dir = (
            args.output_dir.resolve()
            if args.output_dir is not None
            else input_path.parent
        )
        output_name = (
            args.output_name if args.output_name is not None else input_path.stem
        )

        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", output_name):
            raise UserError("Invalid output name.")

        case = load_case(config_path)

        output_path = output_dir / f"{output_name}_{case.loading_name}.inp"

        try:
            output_dir.mkdir(parents=True, exist_ok=True)
        except OSError as e:
            raise UserError(f"Failed to create output directory: {e}") from e

        if args.verbose:
            console.print("Preparing finite element model...")
            convert(input_path, output_path, case, verbose=True)
        else:
            with console.status("Preparing finite element model..."):
                convert(input_path, output_path, case)

        console.print("[green]✔ Finite element model prepared.[/green]")

        try:
            rel = output_path.relative_to(Path.cwd())
        except ValueError:
            rel = output_path

        console.print(f"\n💾 Wrote {rel} as output", highlight=False)

        return 0

    except UserError as e:
        console.print(f"[bold red]✖ Error:[/bold red] {e}")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
