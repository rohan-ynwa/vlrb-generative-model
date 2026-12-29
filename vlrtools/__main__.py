"""Single entry point: `vlrtools <stage> [args]`."""
import importlib
import sys

STAGES = {
    "call-receptors": ("call_receptors", "reads to full-length receptors"),
    "segment": ("segment_motif", "receptors to modules, published motifs"),
    "build-vocab": ("build_vocab", "modules to tokens, vocabulary by rule"),
}


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if not argv or argv[0] in ("-h", "--help") or argv[0] not in STAGES:
        print(__doc__)
        print("\nStages:")
        for name, (_, desc) in STAGES.items():
            print(f"  {name:15} {desc}")
        print("\nRun a stage with --help for its own arguments.")
        return 0 if argv and argv[0] in ("-h", "--help") else 2
    mod = importlib.import_module(f"vlrtools.{STAGES[argv[0]][0]}")
    sys.argv = [f"vlrtools {argv[0]}"] + argv[1:]
    return mod.main(argv[1:]) if "main" in dir(mod) else mod.main()


if __name__ == "__main__":
    raise SystemExit(main())
