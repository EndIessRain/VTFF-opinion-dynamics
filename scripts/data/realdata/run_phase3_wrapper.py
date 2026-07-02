from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
import traceback
import time


def main() -> None:
    base = Path(__file__).resolve().parents[2]
    out_dir = base / "outputs" / "processed"
    out_dir.mkdir(parents=True, exist_ok=True)
    log_path = out_dir / "phase3_wrapper_status.log"

    script_path = base / "src" / "realdata" / "phase3_simulate_real_network.py"

    with open(log_path, "w", encoding="utf-8") as f:
        f.write("[Wrapper] start\n")
        f.write(f"[Wrapper] script={script_path}\n")
        f.flush()
        start = time.time()
        try:
            with redirect_stdout(f), redirect_stderr(f):
                import runpy

                runpy.run_path(str(script_path), run_name="__main__")
            f.write("\n[Wrapper] success\n")
        except Exception:
            f.write("\n[Wrapper] failed\n")
            f.write(traceback.format_exc())
        finally:
            elapsed = time.time() - start
            f.write(f"[Wrapper] elapsed_sec={elapsed:.2f}\n")


if __name__ == "__main__":
    main()
