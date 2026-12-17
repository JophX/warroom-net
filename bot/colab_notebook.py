"""Writes the Colab notebook that trains WarRoom-Net on an A100 (28 Oct).

    python -m bot.colab_notebook        # -> C:\\WarRoomBot\\colab\\WarRoomNet_train.ipynb
"""
import json
import os

CELLS = [
    ("markdown", "# WarRoom-Net training on Colab\nRuntime: **A100 GPU** (Runtime > Change runtime type). Run all cells. "
                 "Checkpoints are written to Drive (`WarRoomBot/models/colab_v2`) after every chunk and sync back to the PC."),
    ("code", "from google.colab import drive\ndrive.mount('/content/drive')\n"
             "D = '/content/drive/MyDrive/WarRoomBot/colab'\nOUT = '/content/drive/MyDrive/WarRoomBot/models/colab_v2'\n"
             "import os; os.makedirs(OUT, exist_ok=True)\n!nvidia-smi --query-gpu=name,memory.total --format=csv"),
    ("code", "# the data to the GPU machine's own disk (reading from Drive during training would be slow)\n"
             "!mkdir -p /content/data /content/wr\n"
             "!cd /content/wr && tar -xf {D}/code.tar && tar -xf {D}/vocab.tar\n"
             "!ls {D}/data_*.tar | xargs -P 8 -I{{}} tar -xf {{}} -C /content/data\n"
             "!echo files: $(ls /content/data | wc -l)"),
    ("code", "import os\nos.environ['WARROOM_VOCAB'] = '/content/wr/vocab'\nos.environ['PYTHONIOENCODING'] = 'utf-8'\n"
             "# batch 512 (4x the PC's), learning rate scaled with it; a checkpoint to Drive after every 1,500 files\n"
             "!cd /content/wr && python -m bot.imitate train --stream --data /content/data --out {OUT} "
             "--epochs 3 --bs 512 --lr 1.2e-3 --chunk 1500 --val-files 300 2>&1 | grep -v Warning"),
]


def main():
    nb = {"nbformat": 4, "nbformat_minor": 5,
          "metadata": {"accelerator": "GPU", "colab": {"gpuType": "A100", "machine_shape": "hm"},
                       "kernelspec": {"name": "python3", "display_name": "Python 3"}},
          "cells": []}
    for kind, src in CELLS:
        cell = {"cell_type": kind, "metadata": {}, "source": src.splitlines(keepends=True)}
        if kind == "code":
            cell.update({"execution_count": None, "outputs": []})
        nb["cells"].append(cell)
    out = r"C:\WarRoomBot\colab\WarRoomNet_train.ipynb"
    os.makedirs(os.path.dirname(out), exist_ok=True)
    json.dump(nb, open(out, "w", encoding="utf-8"), indent=1)
    print(out)


if __name__ == "__main__":
    main()
