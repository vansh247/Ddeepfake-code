from .cli import get_commands, parse_arguments


if __name__ == "__main__":
    args = parse_arguments()
    get_commands()[args.cmd](args)
