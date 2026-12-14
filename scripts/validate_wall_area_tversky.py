"""Run wall validation with the historical Tversky-trained checkpoint."""
if __package__:
    from .validate_wall_area import ROOT, main
else:
    from validate_wall_area import ROOT, main


if __name__ == "__main__":
    main(checkpoint=ROOT / "models/checkpoints_tversky/best_model.pt", count_missed=True)
