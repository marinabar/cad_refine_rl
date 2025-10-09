import os
os.environ["TOKENIZERS_PARALLELISM"] = "false"
import torch
import torch.optim as optim
from dataclasses import dataclass

from transformers import AutoProcessor, Qwen2VLForConditionalGeneration, get_constant_schedule

from trl import TrlParser
from trl.trainer.grpo_config import GRPOConfig
from datasets import load_from_disk

from rewards import get_reward_function
from grpo_trainer import TopSampleGRPOTrainer
from metrics_async import init_pool, close_pool

SEED = 96
MODEL_ID = "Qwen/Qwen2-VL-2B-Instruct" # processor used
HF_DATASET = "./datasets/rendered_test"


@dataclass
class RewardArgs:
    failure_reward: float = -10.0
    iou_coef: float = 10.0
    cd_coef: float = 0.0
    auc_coef: float = 0.0
    get_nc: bool = False
    # how many points to sample from surface
    nc_n_points: int = 16384
    # what percentage of overall mesh extents to look for neighbors in
    nc_tol: int = 5
    print_sample_steps: int = 25
    pool_size: int = 16
    r_mode: str = "10_iou"

@dataclass
class TrainingArgs:
    sft_path: str = "/workspace-SR008.nfs2/users/zhemchuzhnikov/iterative_generation/train/work_dirs/qwen2vl_image2code_stls_v2_aug_updated/final_model"
    clip_cov: bool = False
    top_samples: int = 4

parser = TrlParser((GRPOConfig, RewardArgs, TrainingArgs))
grpo, rargs, targs = parser.parse_args_and_config()

init_pool(rargs.pool_size)

torch.manual_seed(SEED)
torch.cuda.manual_seed_all(SEED)

processor = AutoProcessor.from_pretrained(MODEL_ID, padding_side="left", use_fast=True, trust_remote_code=True)
processor.image_processor.do_resize = False
processor.image_processor.do_center_crop = False
processor.image_processor.do_rescale = True
processor.image_processor.do_normalize = True

model = Qwen2VLForConditionalGeneration.from_pretrained(
    pretrained_model_name_or_path=targs.sft_path,
    torch_dtype=torch.bfloat16,
    attn_implementation="flash_attention_2",
    trust_remote_code=True, 
)
model.enable_input_require_grads() 

hf_dataset = load_from_disk(HF_DATASET)

optimizer = optim.AdamW(model.parameters(), lr=grpo.learning_rate)
lr_scheduler = get_constant_schedule(optimizer)

nc_params = {
    "get_nc": rargs.get_nc,
    "n_points" : rargs.nc_n_points, 
    "tol" : rargs.nc_tol,
}
reward_fn = get_reward_function(failure_reward=rargs.failure_reward, iou_coef=rargs.iou_coef, cd_coef=rargs.cd_coef, 
            auc_coef=rargs.auc_coef, nc_params=nc_params, mode=rargs.r_mode, print_every = rargs.print_sample_steps)


# those parameters will be passed to vllm generation trainer
bad_words = ["<|image_pad|>", "<|vision_pad|>", "<|vision_start|>", "<|vision_end|>", "<|video_pad|>"]
ids = [processor.tokenizer.convert_tokens_to_ids(t) for t in bad_words if processor.tokenizer.convert_tokens_to_ids(t) != processor.tokenizer.unk_token_id]
grpo.generation_kwargs = { 
    "bad_words":bad_words,
    "stop_token_ids": ids
}

# we override the steps_per_generation to generate all N samples at once per prompt and not be limited by batch size
# because we custom repeat the samples 
grpo.steps_per_generation = 1
grpo.max_steps = grpo.num_train_epochs * len(hf_dataset) * grpo.num_iterations // (grpo.per_device_train_batch_size * int(os.environ["WORLD_SIZE"]))
print(f"Total training steps : {grpo.max_steps} ")
# we train based on steps not epochs
grpo.num_train_epochs = 0

trainer = TopSampleGRPOTrainer(
    clip_cov=targs.clip_cov,
    top_samples=targs.top_samples,
    model=model,
    processing_class=processor,
    reward_funcs=[reward_fn],
    train_dataset=hf_dataset,
    args=grpo,
    optimizers=(optimizer, lr_scheduler),
)

trainer.train(
    resume_from_checkpoint=None
)

close_pool()