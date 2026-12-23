"""Command-line interface for timelapse processing."""

from pathlib import Path
from typing import Optional

import typer
from rich.console import Console
from rich.panel import Panel
from rich.progress import Progress, SpinnerColumn, TextColumn
from rich.table import Table

from . import bg_plate, pipeline, batch, overlay as overlay_mod
from .presets import ProcessingPreset

import logging
from rich.logging import RichHandler

app = typer.Typer(help="Timelapse Xform - Plant timelapse image processing toolkit")
console = Console()

@app.callback()
def main(
    verbose: bool = typer.Option(False, "--verbose", "-v", help="Enable verbose logging"),
):
    """
    Timelapse Xform - Plant timelapse image processing toolkit
    """
    level = logging.DEBUG if verbose else logging.INFO
    
    # Configure logging
    logging.basicConfig(
        level=level,
        format="%(message)s",
        datefmt="[%X]",
        handlers=[RichHandler(console=console, markup=True, show_path=False)]
    )


@app.command()
def process(
    input_dir: Path = typer.Argument(..., help="Input directory containing frames"),
    preset_path: Path = typer.Argument(..., help="Path to preset YAML file"),
    output_dir: Optional[Path] = typer.Option(None, "--output", "-o", help="Output directory"),
    save_masks: bool = typer.Option(True, "--no-masks", help="Don't save mask files"),
    save_metrics: bool = typer.Option(True, "--no-metrics", help="Don't save metrics files"),
):
    """Process a folder of frames using a preset."""
    if not input_dir.exists():
        console.print(f"[red]Error: Input directory does not exist: {input_dir}[/red]")
        raise typer.Exit(1)

    if not preset_path.exists():
        console.print(f"[red]Error: Preset file does not exist: {preset_path}[/red]")
        raise typer.Exit(1)

    if output_dir is None:
        output_dir = input_dir / "processed"

    console.print(f"[green]Processing frames from {input_dir}[/green]")
    console.print(f"[green]Using preset: {preset_path}[/green]")
    console.print(f"[green]Output directory: {output_dir}[/green]")

    with Progress(
        SpinnerColumn(), TextColumn("[progress.description]{task.description}"), console=console
    ) as progress:
        task = progress.add_task("Processing frames...", total=None)

        success = pipeline.process_folder(
            input_dir, output_dir, preset_path, save_masks, save_metrics
        )

        if success:
            progress.update(task, description="Processing completed successfully!")
            console.print(f"[green]✓ Processing completed! Output saved to {output_dir}[/green]")
        else:
            progress.update(task, description="Processing failed!")
            console.print("[red]✗ Processing failed![/red]")
            raise typer.Exit(1)


@app.command()
def preview(
    input_dir: Path = typer.Argument(..., help="Input directory containing frames"),
    preset_path: Path = typer.Argument(..., help="Path to preset YAML file"),
    output_dir: Optional[Path] = typer.Option(None, "--output", "-o", help="Output directory"),
    every: int = typer.Option(10, "--every", "-e", help="Sample every Nth frame"),
    max_frames: int = typer.Option(
        50, "--max-frames", "-m", help="Maximum number of preview frames"
    ),
):
    """Create a preview with sampled frames."""
    if not input_dir.exists():
        console.print(f"[red]Error: Input directory does not exist: {input_dir}[/red]")
        raise typer.Exit(1)

    if not preset_path.exists():
        console.print(f"[red]Error: Preset file does not exist: {preset_path}[/red]")
        raise typer.Exit(1)

    if output_dir is None:
        output_dir = input_dir.parent / f"{input_dir.name}_preview"

    console.print(f"[green]Creating preview from {input_dir}[/green]")
    console.print(f"[green]Using preset: {preset_path}[/green]")
    console.print(f"[green]Output directory: {output_dir}[/green]")
    console.print(f"[green]Sampling every {every} frames, max {max_frames} frames[/green]")

    with Progress(
        SpinnerColumn(), TextColumn("[progress.description]{task.description}"), console=console
    ) as progress:
        task = progress.add_task("Creating preview...", total=None)

        success = pipeline.create_preview(input_dir, output_dir, preset_path, every, max_frames)

        if success:
            progress.update(task, description="Preview created successfully!")
            console.print(f"[green]✓ Preview created! Output saved to {output_dir}[/green]")
        else:
            progress.update(task, description="Preview creation failed!")
            console.print("[red]✗ Preview creation failed![/red]")
            raise typer.Exit(1)


@app.command()
def build(
    input_dir: Path = typer.Argument(..., help="Input directory containing frames"),
    preset_path: Path = typer.Argument(..., help="Path to preset YAML file"),
    output_path: Optional[Path] = typer.Option(None, "--output", "-o", help="Output video file"),
    use_processed: bool = typer.Option(
        True, "--use-processed", help="Use processed frames directory"
    ),
):
    """Build final video from frames."""
    if not input_dir.exists():
        console.print(f"[red]Error: Input directory does not exist: {input_dir}[/red]")
        raise typer.Exit(1)

    if not preset_path.exists():
        console.print(f"[red]Error: Preset file does not exist: {preset_path}[/red]")
        raise typer.Exit(1)

    if output_path is None:
        output_path = input_dir.parent / f"{input_dir.name}.mp4"

    console.print(f"[green]Building video from {input_dir}[/green]")
    console.print(f"[green]Using preset: {preset_path}[/green]")
    console.print(f"[green]Output video: {output_path}[/green]")

    with Progress(
        SpinnerColumn(), TextColumn("[progress.description]{task.description}"), console=console
    ) as progress:
        task = progress.add_task("Building video...", total=None)

        success = pipeline.build_video(input_dir, output_path, preset_path, use_processed)

        if success:
            progress.update(task, description="Video built successfully!")
            console.print(f"[green]✓ Video built successfully! Output: {output_path}[/green]")
        else:
            progress.update(task, description="Video building failed!")
            console.print("[red]✗ Video building failed![/red]")
            raise typer.Exit(1)


@app.command()
def make_plate(
    input_dir: Path = typer.Argument(..., help="Input directory containing background frames"),
    output_path: Path = typer.Argument(..., help="Output background plate image"),
    method: str = typer.Option("median", "--method", "-m", help="Method: median, mean, or mode"),
):
    """Build a background plate from frames."""
    if not input_dir.exists():
        console.print(f"[red]Error: Input directory does not exist: {input_dir}[/red]")
        raise typer.Exit(1)

    console.print(f"[green]Building background plate from {input_dir}[/green]")
    console.print(f"[green]Method: {method}[/green]")
    console.print(f"[green]Output: {output_path}[/green]")

    with Progress(
        SpinnerColumn(), TextColumn("[progress.description]{task.description}"), console=console
    ) as progress:
        task = progress.add_task("Building background plate...", total=None)

        try:
            bg_plate.build_background_plate(input_dir, output_path, method)
            progress.update(task, description="Background plate created successfully!")
            console.print(f"[green]✓ Background plate created! Output: {output_path}[/green]")
        except Exception as e:
            progress.update(task, description="Background plate creation failed!")
            console.print(f"[red]✗ Background plate creation failed: {e}[/red]")
            raise typer.Exit(1)


@app.command()
def tune(
    input_path: Path = typer.Argument(..., help="Input image file"),
    preset_path: Optional[Path] = typer.Option(
        None, "--preset", "-p", help="Preset file to load/save"
    ),
    output_path: Optional[Path] = typer.Option(None, "--output", "-o", help="Output image file"),
):
    """Open tuning UI for a single image."""
    try:
        from .ui.app import TuningApp

        if not input_path.exists():
            console.print(f"[red]Error: Input image does not exist: {input_path}[/red]")
            raise typer.Exit(1)

        console.print(f"[green]Opening tuning UI for {input_path}[/green]")

        # Load preset if provided
        preset = None
        if preset_path and preset_path.exists():
            preset = ProcessingPreset.load(preset_path)
            console.print(f"[green]Loaded preset: {preset.name}[/green]")

        # Create and run tuning app
        app = TuningApp(input_path, preset, preset_path, output_path)
        app.run()

    except ImportError:
        console.print(
            "[red]Error: UI module not available. Install with: pip install tlpx[ui][/red]"
        )
        raise typer.Exit(1)
    except Exception as e:
        console.print(f"[red]Error opening tuning UI: {e}[/red]")
        raise typer.Exit(1)
    except Exception as e:
        if "xcb" in str(e).lower():
            console.print("[red]Qt 'xcb' platform plugin missing.[/red]")
            console.print(
                "Install: sudo apt-get install libxcb-cursor0 libxcb-icccm4 libxcb-image0 "
                "libxcb-keysyms1 libxcb-render-util0 libxcb-xinerama0 libxcb-xfixes0 "
                "libxcb-randr0 libxcb-shape0 libxcb-sync1 libxcb-xkb1 libxkbcommon-x11-0 libgl1"
            )
        console.print(f"[red]Error opening tuning UI: {e}[/red]")
        raise typer.Exit(1)


@app.command()
def info(preset_path: Path = typer.Argument(..., help="Path to preset YAML file")):
    """Show information about a processing preset."""
    if not preset_path.exists():
        console.print(f"[red]Error: Preset file does not exist: {preset_path}[/red]")
        raise typer.Exit(1)

    info = pipeline.get_pipeline_info(preset_path)

    if "error" in info:
        console.print(f"[red]Error loading preset: {info['error']}[/red]")
        raise typer.Exit(1)

    # Create info table
    table = Table(title=f"Preset: {info['preset_name']}")
    table.add_column("Module", style="cyan")
    table.add_column("Status", style="green")
    table.add_column("Details", style="yellow")

    for module_name, module_info in info["modules"].items():
        if isinstance(module_info, dict):
            enabled = "✓ Enabled" if module_info.get("enabled", True) else "✗ Disabled"
            details = module_info.get("method", "N/A")
        else:
            enabled = "✓ Enabled"
            details = str(module_info)

        table.add_row(module_name.title(), enabled, details)

    console.print(table)
    console.print(f"\n[dim]{info['preset_description']}[/dim]")


@app.command()
def create_preset(
    name: str = typer.Option("New Preset", "--name", "-n", help="Preset name"),
    output_path: Path = typer.Argument(..., help="Output preset file path"),
    type: str = typer.Option(
        "default", "--type", "-t", help="Preset type: default, plate, smart, ml"
    ),
):
    """Create a new processing preset."""
    preset_map = {
        "default": ProcessingPreset.create_default,
        "plate": ProcessingPreset.create_plate_subtraction,
        "smart": ProcessingPreset.create_smart_threshold,
        "ml": ProcessingPreset.create_ml_cutout,
    }

    if type not in preset_map:
        console.print(f"[red]Error: Unknown preset type: {type}[/red]")
        console.print(f"Available types: {', '.join(preset_map.keys())}")
        raise typer.Exit(1)

    # Create preset
    preset = preset_map[type]()
    preset.name = name

    # Save preset
    try:
        preset.save(output_path)
        console.print(f"[green]✓ Preset created successfully![/green]")
        console.print(f"[green]Saved to: {output_path}[/green]")
    except Exception as e:
        console.print(f"[red]✗ Failed to save preset: {e}[/red]")
        raise typer.Exit(1)


@app.command()
def overlay(
    video_path: Path = typer.Argument(..., help="Input video path (mp4/mov)"),
    metrics_path: Path = typer.Argument(..., help="Metrics CSV path"),
    config_path: Path = typer.Option(..., "--config", "-c", help="Overlay config YAML"),
    output_path: Path = typer.Option(..., "--output", "-o", help="Output video path"),
):
    """
    Apply data overlays to a video file.
    """
    try:
        import yaml
        if not config_path.exists():
            console.print(f"[red]Config file not found: {config_path}[/red]")
            raise typer.Exit(code=1)
            
        with open(config_path, "r") as f:
            data = yaml.safe_load(f)
        
        # Load config
        config = overlay_mod.OverlayConfig(**data)
        
        # Run engine
        engine = overlay_mod.OverlayEngine(config)
        console.print(f"[green]Applying overlays...[/green]")
        engine.process_video(video_path, output_path, metrics_path)
        console.print(f"[green]Done! Saved to {output_path}[/green]")
        
    except Exception as e:
        console.print(f"[red]Overlay failed: {e}[/red]")
        import logging
        logging.getLogger(__name__).error("Overlay error", exc_info=True)
        raise typer.Exit(code=1)


@app.command()
def list_presets():
    """List available preset types and examples."""
    table = Table(title="Available Preset Types")
    table.add_column("Type", style="cyan")
    table.add_column("Description", style="green")
    table.add_column("Best For", style="yellow")

    table.add_row("default", "General purpose processing", "Most use cases")
    table.add_row(
        "plate", "Background plate subtraction", "Static backgrounds, controlled lighting"
    )
    table.add_row("smart", "HSV-based thresholding", "Plant isolation, green backgrounds")
    table.add_row("ml", "Machine learning cutout", "Complex backgrounds, best quality")

    console.print(table)

    console.print("\n[green]Create a preset with:[/green]")
    console.print("  tlpx create-preset --type smart smart_preset.yml")


if __name__ == "__main__":
    app()
