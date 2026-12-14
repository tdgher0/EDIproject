"""Run the wall validation with the historical 6.25 mm depth filter."""
if __package__:
    from .validate_wall_area import main
else:
    from validate_wall_area import main


if __name__ == "__main__":
    main(depth_jump=0.00625)
