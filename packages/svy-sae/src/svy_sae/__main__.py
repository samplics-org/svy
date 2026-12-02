from importlib.metadata import version


def main() -> None:
    print(f"svy-sae version {version('svy-sae')}")


if __name__ == "__main__":
    main()
