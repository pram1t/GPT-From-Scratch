from pathlib import Path
from src.data.dataset_loader import load_texts
from src.utils.config import load_config


script_dir = Path(__file__).resolve().parents[2]
print(" the dir is: ",script_dir)

file_path = script_dir / "configs"/ "training" / "default.yaml"
print(" the file is: ",file_path)

#config = load_config(file_path)
data_config = load_config(file_path, selection="data")

dataset_name = data_config["dataset_name"]
dataset_config = data_config["dataset_config"]
split = data_config["split"]
streaming = data_config["streaming"]
max_documents = data_config["max_documents"]
#validation_ratio = data_config["validation_ratio"]


tests = load_texts(max_documents, dataset_name, dataset_config, split, streaming)
first_text = next(tests)
print(" the first text is: ",first_text)