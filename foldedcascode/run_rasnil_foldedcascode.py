import os
import sys
import time

from rasnil_config import RASNILConfig
from rasnil_optimizer import RASNILRunner


class Logger:
    def __init__(self, filename="log.txt"):
        self.terminal = sys.stdout
        self.log = open(filename, "w", encoding="utf-8", buffering=1)

    def write(self, message):
        self.terminal.write(message)
        self.log.write(message)

    def flush(self):
        self.terminal.flush()
        self.log.flush()


def main():
    base_dir = os.path.dirname(os.path.abspath(__file__))
    result_dir = os.path.join(base_dir, "my_model_results")
    os.makedirs(result_dir, exist_ok=True)

    log_path = os.path.join(result_dir, "log.txt")
    sys.stdout = Logger(log_path)

    print(f"日志文件路径: {log_path}")
    print(f"开始时间: {time.strftime('%Y-%m-%d %H:%M:%S', time.localtime())}")
    print("=== RASNIL-original FoldedCascode baseline run start ===")
    print(f"Output dir: {result_dir}")

    for seed in [8,9]:
        print(f"--- running seed={seed} ---")
        cfg = RASNILConfig(random_seed=seed)
        runner = RASNILRunner(cfg=cfg, result_dir=result_dir, seed=seed)
        runner.run()
        print(f"--- seed={seed} done ---")

    print("=== RASNIL-original FoldedCascode baseline run done ===")
    print(f"结束时间: {time.strftime('%Y-%m-%d %H:%M:%S', time.localtime())}")


if __name__ == "__main__":
    main()
