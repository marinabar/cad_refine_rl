# this script creates a serialized huggingface dataset from an STLImageToCode by 
# rendering each mesh and normalizing the image based on qwen_vl process_vision_info

import os
from pathlib import Path
os.environ["TOKENIZERS_PARALLELISM"] = "false"
from multiview_dataset import STLImageToCode, _get_patch_size, IMAGE_SIZE, _pad_to_multiple
from datasets import Dataset, Features, Value, Image as HFImage
from transformers import AutoProcessor, Qwen2VLForConditionalGeneration

import torch
from qwen_vl_utils.vision_process import fetch_image

SEED = 99
MODEL_ID = "Qwen/Qwen2-VL-2B-Instruct"

# path to meshes
STLS_ROOT   = Path("/workspace-SR008.nfs2/users/zhemchuzhnikov/iterative_generation/train/stls_v2")

# path to txt files with names of train and validation folders
#TRAIN_SPLIT = Path("/workspace-SR008.nfs2/users/zhemchuzhnikov/iterative_generation/elistratovm/CADEvolve/clustering/train_list")
VAL_SPLIT   = Path("/workspace-SR008.nfs2/users/zhemchuzhnikov/iterative_generation/elistratovm/CADEvolve/clustering/val_list")

# we need to load the model to get the config VISION_PATCH padding value
model = Qwen2VLForConditionalGeneration.from_pretrained(
    MODEL_ID,
    torch_dtype=torch.bfloat16,
    attn_implementation="flash_attention_2"
)

processor = AutoProcessor.from_pretrained(MODEL_ID, padding_side="left", use_fast=True, trust_remote_code=True)

processor.image_processor.do_resize = False
processor.image_processor.do_center_crop = False
processor.image_processor.do_rescale = True
processor.image_processor.do_normalize = True
processor.image_processor.max_pixels = 280*280
processor.image_processor.min_pixels = 280*280


VISION_PATCH_MULTIPLE = _get_patch_size(model)
print(f"[init] Vision patch multiple set to {VISION_PATCH_MULTIPLE}")


data = STLImageToCode(STLS_ROOT, split_file=VAL_SPLIT, img_size=IMAGE_SIZE, size=500)

#### render image and add conversational format prompt --------------------------------------------------

def make_data(_, idx):
    ex = data[idx]
    if ex is None:
        return {"image": None, "instruction": "", "mesh_path": "", "prompt": ""}
    conv = [{"role":"user","content":[{"type":"image"},
                                      {"type":"text","text": ex["instruction"]}]}]
    prompt = processor.apply_chat_template(conv, add_generation_prompt=True)
    ex["image"] = fetch_image({"image": ex["image"]})
    ex["image"] = _pad_to_multiple(ex["image"], VISION_PATCH_MULTIPLE, bg="white") 
    ex["mesh_path"] = str(ex["mesh_path"])
    return {**ex, "prompt": prompt}
### ---------------------------------------------------

new_features = Features({
    "mesh_path": Value("string"),
    "instruction": Value("string"),
    "image": HFImage(),
    "prompt": Value("string"),
})

base = Dataset.from_dict({"i": list(range(len(data)))})
ds = base.map(
    make_data,
    with_indices=True,
    num_proc=156,
    features=new_features,
    writer_batch_size=64,
    remove_columns=["i"]
).filter(lambda ex: ex["image"] is not None)

ds_processed_path = "./datasets/rendered_test"
ds.save_to_disk(ds_processed_path)