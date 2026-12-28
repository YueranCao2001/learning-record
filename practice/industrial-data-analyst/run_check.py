"""Run only the supplementary second-snapshot questions; no holdout access."""
import generate_tools

if __name__ == "__main__":
    generate_tools.SETS.clear()
    generate_tools.SETS["check"] = "check28.json"
    generate_tools.main()
