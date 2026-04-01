import os
import pandas as pd
import torch
import logging
import contextlib
from torch.utils.data import DataLoader
from sentence_transformers import SentenceTransformer, InputExample, losses, models
from transformers import BitsAndBytesConfig, PreTrainedModel
from peft import LoraConfig, get_peft_model

# 环境配置：设定 HuggingFace 镜像端点
os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

@contextlib.contextmanager
def suppress_quantization_to_error():
    """通过上下文管理器拦截底层 .to() 报错，避免修改全局环境。"""
    original_to = PreTrainedModel.to
    
    def safe_to(self, *args, **kwargs):
        try:
            return original_to(self, *args, **kwargs)
        except ValueError as e:
            if "4-bit" in str(e) or "8-bit" in str(e):
                return self
            raise e
            
    PreTrainedModel.to = safe_to
    try:
        yield
    finally:
        PreTrainedModel.to = original_to

class QLoRASentenceTransformer(SentenceTransformer):
    """继承并重写设备挂载逻辑，以适配量化模型。"""
    def to(self, *args, **kwargs):
        return self

# =====================================================================

def main():
    logger.info("[Config] 配置 4-bit 量化参数")
    quantization_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.float16,
        bnb_4bit_use_double_quant=True
    )
    
    logger.info("[Model] 加载基础模型并执行量化注入")
    
    with suppress_quantization_to_error():
        word_embedding_model = models.Transformer(
            "BAAI/bge-m3", 
            model_args={
                "quantization_config": quantization_config,
                "device_map": {"": 0} 
            }
        )
    
    pooling_model = models.Pooling(word_embedding_model.get_word_embedding_dimension())
    
    model = QLoRASentenceTransformer(modules=[word_embedding_model, pooling_model])
    model.max_seq_length = 384
    
    logger.info("[Training] 配置并初始化 LoRA 适配器")
    peft_config = LoraConfig(
        r=16, 
        lora_alpha=32, 
        target_modules=["query", "key", "value"],
        lora_dropout=0.05,
        bias="none",
        task_type="FEATURE_EXTRACTION"
    )
    
    model[0].auto_model = get_peft_model(model[0].auto_model, peft_config)
    model[0].auto_model.print_trainable_parameters()
    
    # 启用梯度检查点以节省显存
    model[0].auto_model.gradient_checkpointing_enable()
    
    if hasattr(model[0].auto_model, "enable_input_require_grads"):
        model[0].auto_model.enable_input_require_grads()

    logger.info("[Data] 读取并解析训练集数据")
    df = pd.read_csv("eeg_domain_triplets_large.csv")
    df = df.dropna()
    
    train_examples = []
    for index, row in df.iterrows():
        example = InputExample(texts=[row['query'], row['positive'], row['hard_negative']])
        train_examples.append(example)

    logger.info(f"[Status] 成功加载 {len(train_examples)} 条训练三元组样本")

    # 设定 Batch Size 为 16 以提升硬件利用率及对比学习效能
    train_dataloader = DataLoader(train_examples, shuffle=True, batch_size=16)
    train_loss = losses.MultipleNegativesRankingLoss(model=model)

    logger.info("[Training] 启动 QLoRA 训练流程")
    
    model.fit(
        train_objectives=[(train_dataloader, train_loss)],
        epochs=3,                  
        warmup_steps=100,
        # 针对 LoRA 微调场景优化学习率
        optimizer_params={'lr': 2e-4}, 
        output_path="./fine_tuned_bge_m3_eeg_qlora", 
        show_progress_bar=True,
        use_amp=True
    )
    
    logger.info("[Status] 模型 QLoRA 微调任务已完成。输出路径: ./fine_tuned_bge_m3_eeg_qlora")

if __name__ == "__main__":
    main()