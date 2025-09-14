# 06_Deep Dive into DPO Algorithm Source Code

## Overview

Direct Preference Optimization (DPO) is a simplified RLHF approach. Compared to the traditional PPO+RLHF pipeline, DPO optimizes the model directly from preference data without an explicit reward model or RL loop. This document analyzes TRL's DPO implementation in depth.

## 1. Core Theory of DPO

### 1.1 Algorithm Principle

The core idea of DPO is to convert the reward optimization problem in RL into a direct supervised learning problem:

1. Traditional RLHF: train reward model → optimize policy with PPO
2. DPO: directly optimize the policy from preference data

### 1.2 Mathematical Formulation

The core DPO loss:

```
L_DPO = -E[(x,y_w,y_l)~D][log σ(β log π_θ(y_w|x)/π_ref(y_w|x) - β log π_θ(y_l|x)/π_ref(y_l|x))]
```

Where:
- y_w: preferred answer (chosen)
- y_l: less preferred answer (rejected)
- π_θ: current policy model
- π_ref: reference model
- β: temperature controlling deviation from the reference

## 2. DPO Configuration (DPOConfig)

### 2.1 Config Class Structure

```python
@dataclass
class DPOConfig(TrainingArguments):
    """DPO training config, inherits from TrainingArguments"""
    
    # Model-related
    model_init_kwargs: Optional[dict[str, Any]] = None
    ref_model_init_kwargs: Optional[dict[str, Any]] = None
    disable_dropout: bool = True
    
    # Data processing
    max_prompt_length: Optional[int] = 512
    max_completion_length: Optional[int] = None
    max_length: Optional[int] = 1024
    truncation_mode: str = "keep_end"
    
    # Core training params
    loss_type: list[str] = ["sigmoid"]  # support multiple loss types
    beta: float = 0.1                    # temperature
    label_smoothing: float = 0.0         # label smoothing
    reference_free: bool = False         # reference-free mode
    
    # f-divergence type
    f_divergence_type: FDivergenceType = FDivergenceType.REVERSE_KL
```

### 2.2 Key Config Explanations

1. Loss types: up to 15 variants supported
   - sigmoid: original DPO loss
   - ipo: IPO loss
   - hinge: hinge loss
   - robust: robust DPO
   - etc.

2. Data handling strategies:
   - truncation_mode: keep start/end
   - padding_free: padding-free training (memory efficient)

## 3. DPO Trainer Core Implementation

### 3.1 Class Overview

```python
class DPOTrainer(Trainer):
    """
    DPO trainer, inherits from Transformers' Trainer.
    Compared to PPO, the architecture is simplified:
    - No separate value network
    - No explicit RL loop
    - Direct supervised optimization
    """
```

### 3.2 Initialization

```python
def __init__(
    self,
    model: Union[str, nn.Module, PreTrainedModel],
    ref_model: Optional[Union[PreTrainedModel, nn.Module, str]] = None,
    args: Optional[DPOConfig] = None,
    # ... other args
):
    # 1. Model handling — simplified management
    if isinstance(model, str):
        model = self._create_model_from_path(model, args)
    
    # 2. Reference model handling — key difference
    if ref_model:
        self.ref_model = ref_model
    elif self.is_peft_model or args.precompute_ref_log_probs:
        # No separate reference model needed with PEFT or precomputed ref logprobs
        self.ref_model = None  
    else:
        # Create a copy as reference model
        self.ref_model = create_reference_model(model)
```

Key differences vs PPO:
- PPO needs: policy_model + value_model + reward_model + ref_model
- DPO needs only: model + optional ref_model

### 3.3 Data Preprocessing

#### 3.3.1 Data Format

Expected input:
```python
{
    "prompt": "user input",
    "chosen": "preferred answer", 
    "rejected": "less preferred answer"
}
```

#### 3.3.2 Tokenization

```python
@staticmethod
def tokenize_row(
    features: dict[str, str],
    processing_class: PreTrainedTokenizerBase,
    max_prompt_length: Optional[int] = None,
    max_completion_length: Optional[int] = None,
    add_special_tokens: bool = True,
) -> dict[str, list[int]]:
    """
    Tokenize a single row.
    
    Steps:
    1. Tokenize prompt, chosen, and rejected separately
    2. Add special tokens (EOS, etc.)
    3. Truncate to length limits
    """
    tokenizer = processing_class
    
    prompt_input_ids = tokenizer(features["prompt"], add_special_tokens=False)["input_ids"]
    chosen_input_ids = tokenizer(features["chosen"], add_special_tokens=False)["input_ids"] 
    rejected_input_ids = tokenizer(features["rejected"], add_special_tokens=False)["input_ids"]
    
    chosen_input_ids = chosen_input_ids + [tokenizer.eos_token_id]
    rejected_input_ids = rejected_input_ids + [tokenizer.eos_token_id]
    
    if max_prompt_length is not None:
        prompt_input_ids = prompt_input_ids[-max_prompt_length:]
    if max_completion_length is not None:
        chosen_input_ids = chosen_input_ids[:max_completion_length]
        rejected_input_ids = rejected_input_ids[:max_completion_length]
    
    return {
        "prompt_input_ids": prompt_input_ids,
        "chosen_input_ids": chosen_input_ids, 
        "rejected_input_ids": rejected_input_ids,
    }
```

#### 3.3.3 Concatenation Strategy

```python
@staticmethod
def concatenated_inputs(
    batch: dict[str, Union[list, torch.LongTensor]], 
    padding_value: int
) -> dict[str, torch.LongTensor]:
    """
    Concatenate chosen and rejected inputs into a single tensor
    
    Key optimization in DPO:
    - Avoid two forward passes
    - Improve FSDP and parallel efficiency
    """
    concatenated_batch = {}
    for k in batch:
        if k.startswith("chosen") and "input_ids" in k:
            key = k.replace("chosen_", "")
            concatenated_batch[key] = torch.cat([batch[f"chosen_{key}"], batch[f"rejected_{key}"]], dim=0)
    
    return concatenated_batch
```

## 4. DPO Loss Implementation

### 4.1 Core Loss

```python
def dpo_loss(
    self,
    chosen_logps: torch.FloatTensor,      # log prob for chosen
    rejected_logps: torch.FloatTensor,    # log prob for rejected  
    ref_chosen_logps: torch.FloatTensor,  # ref log prob for chosen
    ref_rejected_logps: torch.FloatTensor, # ref log prob for rejected
    loss_type: str = "sigmoid",
    model_output: dict[str, torch.FloatTensor] = None,
) -> tuple[torch.FloatTensor, torch.FloatTensor, torch.FloatTensor]:
    """
    Core DPO loss implementation
    """
    device = self.accelerator.device
    
    # Log-ratio vs reference model
    chosen_logratios = chosen_logps.to(device) - (not self.reference_free) * ref_chosen_logps.to(device)
    rejected_logratios = rejected_logps.to(device) - (not self.reference_free) * ref_rejected_logps.to(device)
    
    # f-divergence support
    if self.f_divergence_type == FDivergenceType.ALPHA_DIVERGENCE.value:
        alpha_coef = self.f_alpha_divergence_coef
        logits = (cap_exp(rejected_logratios * -alpha_coef) - cap_exp(chosen_logratios * -alpha_coef)) / alpha_coef
    else:
        # Standard path
        logratios = chosen_logps - rejected_logps
        if self.reference_free:
            ref_logratios = torch.tensor([0], dtype=logratios.dtype, device=logratios.device)
        else:
            ref_logratios = ref_chosen_logps - ref_rejected_logps
        logits = logratios - ref_logratios
        
        if self.f_divergence_type == FDivergenceType.JS_DIVERGENCE.value:
            logits -= F.softplus(chosen_logratios) - F.softplus(rejected_logratios)
    
    # Loss by type
    if loss_type == "sigmoid":
        losses = (
            -F.logsigmoid(self.beta * logits) * (1 - self.label_smoothing)
            - F.logsigmoid(-self.beta * logits) * self.label_smoothing
        )
    elif loss_type == "ipo":
        losses = (logits - 1 / (2 * self.beta)) ** 2
    elif loss_type == "hinge":
        losses = torch.relu(1 - self.beta * logits)
    # ... other loss types
    
    # Implicit rewards
    chosen_rewards = self.beta * chosen_logratios
    rejected_rewards = self.beta * rejected_logratios
    
    return losses, chosen_rewards, rejected_rewards
```

### 4.2 Combining Multiple Losses

DPO supports combining multiple loss types:

```python
# In get_batch_loss_metrics
losses = 0
chosen_rewards = 0  
rejected_rewards = 0

for idx, loss_type in enumerate(self.loss_type):
    _losses, _chosen_rewards, _rejected_rewards = self.dpo_loss(
        model_output["chosen_logps"],
        model_output["rejected_logps"], 
        ref_chosen_logps,
        ref_rejected_logps,
        loss_type,
        model_output,
    )
    
    weight = self.loss_weights[idx] if self.loss_weights else 1.0
    losses = losses + _losses * weight
    chosen_rewards = chosen_rewards + _chosen_rewards * weight  
    rejected_rewards = rejected_rewards + _rejected_rewards * weight
```

## 5. Forward Pass Optimizations

### 5.1 Concatenated Forward

```python
def concatenated_forward(
    self, 
    model: nn.Module, 
    batch: dict[str, Union[list, torch.LongTensor]], 
    is_ref_model: bool = False
) -> dict[str, torch.Tensor]:
    """
    Key optimization: concatenated forward pass
    
    Advantages:
    1. Avoid two forward passes (chosen + rejected)
    2. Improve efficiency for FSDP and distributed training  
    3. Reduce memory usage
    """
    num_examples = batch["prompt_input_ids"].shape[0]
    
    concatenated_batch = self.concatenated_inputs(batch, padding_value=self.padding_value)
    
    prompt_input_ids = concatenated_batch["prompt_input_ids"]
    completion_input_ids = concatenated_batch["completion_input_ids"]
    
    if not self.is_encoder_decoder:
        input_ids = torch.cat((prompt_input_ids, completion_input_ids), dim=1)
        attention_mask = torch.cat((prompt_attention_mask, completion_attention_mask), dim=1)
        
        loss_mask = torch.cat(
            (torch.zeros_like(prompt_attention_mask), completion_attention_mask),
            dim=1,
        )
        
        if self.max_length is not None and self.max_length < attention_mask.size(1):
            if self.truncation_mode == "keep_end":
                attention_mask, input_ids, loss_mask = flush_right(attention_mask, input_ids, loss_mask)
                input_ids = input_ids[:, -self.max_length:]
                attention_mask = attention_mask[:, -self.max_length:]
                loss_mask = loss_mask[:, -self.max_length:]
                attention_mask, input_ids, loss_mask = flush_left(attention_mask, input_ids, loss_mask)
        
        outputs = model(input_ids=input_ids, attention_mask=attention_mask, **model_kwargs)
        logits = outputs.logits
    
    per_token_logps = selective_log_softmax(logits, labels, average_log_prob=False)
    return self._get_batch_logps(per_token_logps, labels, loss_mask, num_examples)
```

### 5.2 Log-prob Computation

```python
def _get_batch_logps(
    self,
    logprobs: torch.FloatTensor,
    labels: torch.LongTensor, 
    loss_mask: torch.LongTensor,
    num_examples: int,
) -> dict[str, torch.FloatTensor]:
    """
    Split concatenated logits into chosen/rejected log-probs
    """
    chosen_logprobs = logprobs[:num_examples]
    rejected_logprobs = logprobs[num_examples:]
    
    chosen_loss_mask = loss_mask[:num_examples]
    rejected_loss_mask = loss_mask[num_examples:]
    
    chosen_logps = (chosen_logprobs * chosen_loss_mask).sum(-1)
    rejected_logps = (rejected_logprobs * rejected_loss_mask).sum(-1)
    
    return {
        "chosen_logps": chosen_logps,
        "rejected_logps": rejected_logps,
        "mean_chosen_logits": chosen_logprobs.mean(),
        "mean_rejected_logits": rejected_logprobs.mean(),
    }
```

## 6. Reference Model Handling

### 6.1 Creation and Management

```python
def __init__(self, ...):
    if ref_model:
        self.ref_model = ref_model
    elif self.is_peft_model or args.precompute_ref_log_probs:
        self.ref_model = None
    else:
        self.ref_model = create_reference_model(model)
```

### 6.2 Log-probabilities from Reference Model

```python
def compute_ref_log_probs(self, batch: dict[str, torch.LongTensor]) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute reference model log-probabilities"""
    compute_ref_context_manager = (
        autocast(self.accelerator.device.type) if self._peft_has_been_casted_to_bf16 else nullcontext()
    )
    
    with torch.no_grad(), compute_ref_context_manager:
        if self.ref_model is None:
            # Use the main model but disable adapters
            with self.null_ref_context():
                ref_model_output = self.concatenated_forward(self.model, batch, is_ref_model=True)
        else:
            # Use a separate reference model
            ref_model_output = self.concatenated_forward(self.ref_model, batch, is_ref_model=True)
    
    return ref_model_output["chosen_logps"], ref_model_output["rejected_logps"]

@contextmanager
def null_ref_context(self):
    """
    Provide a reference-model context for PEFT models
    by disabling adapters to simulate a reference model
    """
    if self.is_peft_model:
        # Disable adapters
        with self.model.disable_adapter():
            yield
    else:
        yield
```

## 7. Training Loop Implementation

### 7.1 Core Training Steps

```python
def get_batch_loss_metrics(
    self,
    model: Union[PreTrainedModel, nn.Module],
    batch: dict[str, Union[list, torch.LongTensor]],
    train_eval: Literal["train", "eval"] = "train",
) -> tuple[torch.Tensor, dict[str, float]]:
    """
    Core of DPO training: compute batch loss and metrics
    """
    metrics = {}
    
    # 1. Forward pass to get model outputs
    model_output = self.concatenated_forward(model, batch)
    
    # 2. Get reference model log-probabilities
    if "ref_chosen_logps" in batch and "ref_rejected_logps" in batch:
        # Use precomputed reference log-probs
        ref_chosen_logps = batch["ref_chosen_logps"]  
        ref_rejected_logps = batch["ref_rejected_logps"]
    else:
        # Compute reference log-probs on the fly
        ref_chosen_logps, ref_rejected_logps = self.compute_ref_log_probs(batch)
    
    # 3. Compute combined loss over all loss types
    losses = 0
    chosen_rewards = 0
    rejected_rewards = 0
    
    for idx, loss_type in enumerate(self.loss_type):
        _losses, _chosen_rewards, _rejected_rewards = self.dpo_loss(
            model_output["chosen_logps"],
            model_output["rejected_logps"], 
            ref_chosen_logps,
            ref_rejected_logps,
            loss_type,
            model_output,
        )
        
        weight = self.loss_weights[idx] if self.loss_weights else 1.0
        losses = losses + _losses * weight
        chosen_rewards = chosen_rewards + _chosen_rewards * weight
        rejected_rewards = rejected_rewards + _rejected_rewards * weight
    
    # 4. Compute accuracy and other metrics
    reward_accuracies = (chosen_rewards > rejected_rewards).float()
    
    # 5. Additional loss terms
    if self.args.rpo_alpha is not None:
        losses = losses + self.args.rpo_alpha * model_output["nll_loss"]
    
    if self.use_weighting:
        losses = losses * model_output["policy_weights"]
    
    # 6. Log metrics
    prefix = "eval_" if train_eval == "eval" else ""
    metrics[f"{prefix}rewards/chosen"] = chosen_rewards.mean().item()
    metrics[f"{prefix}rewards/rejected"] = rejected_rewards.mean().item()
    metrics[f"{prefix}rewards/accuracies"] = reward_accuracies.mean().item()
    metrics[f"{prefix}rewards/margins"] = (chosen_rewards - rejected_rewards).mean().item()
    
    return losses.mean(), metrics
```

### 7.2 Loss Computation Method

```python
def compute_loss(
    self,
    model: Union[PreTrainedModel, nn.Module],
    inputs: dict[str, Union[torch.Tensor, Any]],
    return_outputs=False,
    num_items_in_batch=None,
) -> Union[torch.Tensor, tuple[torch.Tensor, dict[str, float]]]:
    """
    DPO loss computation — greatly simplified compared to PPO
    """
    compute_loss_context_manager = (
        autocast(self.accelerator.device.type) if self._peft_has_been_casted_to_bf16 else nullcontext()
    )
    
    with compute_loss_context_manager:
        loss, metrics = self.get_batch_loss_metrics(model, inputs, train_eval="train")
    
    # Move loss to correct device
    loss = loss.to(self.args.device)
    
    # Force logging metrics
    self.store_metrics(metrics, train_eval="train")
    
    if return_outputs:
        return loss, metrics
    return loss
```

## 8. Architectural Comparison with PPO

### 8.1 Model Components Comparison

| Component | PPO | DPO |
|------|-----|-----|
| Policy model | ✓ | ✓ |
| Value model | ✓ | ✗ |
| Reward model | ✓ | ✗ |
| Reference model | ✓ | ✓ (optional) |

### 8.2 Training Flow Comparison

PPO training flow:
1. Generate responses
2. Compute rewards
3. Compute advantages
4. PPO policy update
5. Value function update

DPO training flow:
1. Compute loss directly from preference data
2. Standard gradient descent update

### 8.3 Code Complexity Comparison

```python
# PPO core training loop (simplified)
class PPOTrainer:
    def step(self, queries, responses):
        # 1. Compute rewards
        rewards = self.reward_model(responses)
        
        # 2. Compute values and advantages
        values = self.value_model(queries, responses)
        advantages = self.compute_advantages(rewards, values)
        
        # 3. PPO update
        for _ in range(self.ppo_epochs):
            self.ppo_update(advantages, old_log_probs)
        
        # 4. Value function update  
        self.value_model.update(advantages)

# DPO core training loop (simplified)
class DPOTrainer:
    def compute_loss(self, model, batch):
        # 1. Forward pass
        model_output = self.concatenated_forward(model, batch)
        ref_output = self.compute_ref_log_probs(batch)
        
        # 2. Compute DPO loss
        loss, rewards = self.dpo_loss(model_output, ref_output)
        
        return loss  # Directly return loss, no complex RL loop
```

### 8.4 Memory and Compute Efficiency Comparison

| Aspect | PPO | DPO |
|------|-----|-----|
| Model memory | 4 models | 2 models |
| Training stability | Requires tuning | Relatively stable |
| Computational complexity | High (RL loop) | Low (supervised) |
| Implementation complexity | Complex | Simple |

## 9. Advanced Features in DPO

### 9.1 Padding-free Training

```python
if self.padding_free:
    # Flatten the batch into a single continuous sequence
    # Reduce padding overhead and improve memory efficiency
    # Requires flash_attention_2 support
    flattened_batch = self._flatten_batch(concatenated_batch)
    outputs = model(**flattened_batch)
```

### 9.2 Precomputing Reference Log-probs

```python
if args.precompute_ref_log_probs:
    # Precompute all reference log-probs
    # No reference model needed during training, saving GPU memory
    dataset = dataset.map(self._precompute_ref_log_probs)
```

### 9.3 Liger Kernel Optimization

```python
if args.use_liger_loss:
    # Use Liger fused DPO loss for higher efficiency
    self.dpo_loss_fn = LigerFusedLinearDPOLoss(
        ignore_index=args.label_pad_token_id,
        beta=args.beta,
        use_ref_model=not args.reference_free,
        loss_type=args.loss_type,
    )
```

### 9.4 Multi-adapter Support

```python
# Support switching multiple LoRA adapters
self.model_adapter_name = args.model_adapter_name
self.ref_adapter_name = args.ref_adapter_name

# Use different adapters during training
with self.model.set_adapter(self.model_adapter_name):
    model_output = self.forward(batch)

with self.model.set_adapter(self.ref_adapter_name):  
    ref_output = self.forward(batch)
```

## 10. Usage Examples

### 10.1 Basic DPO Training

```python
from trl import DPOTrainer, DPOConfig
from transformers import AutoModelForCausalLM, AutoTokenizer

# 1. Load model and tokenizer
model = AutoModelForCausalLM.from_pretrained("gpt2")
tokenizer = AutoTokenizer.from_pretrained("gpt2")
tokenizer.pad_token = tokenizer.eos_token

# 2. Configure DPO training
config = DPOConfig(
    learning_rate=5e-7,
    beta=0.1,
    loss_type="sigmoid",
    max_length=512,
    per_device_train_batch_size=2,
)

# 3. Create trainer
trainer = DPOTrainer(
    model=model,
    args=config,
    train_dataset=train_dataset,  # contains prompt, chosen, rejected
    processing_class=tokenizer,
)

# 4. Start training
trainer.train()
```

### 10.2 Advanced Configuration Example

```python
# Multi-loss combination (MPO-style)
config = DPOConfig(
    loss_type=["sigmoid", "bco_pair", "sft"],
    loss_weights=[0.8, 0.2, 1.0],
    beta=0.1,
    label_smoothing=0.1,
    
    # Memory optimization
    padding_free=True,
    precompute_ref_log_probs=True,
    
    # LoRA optimization
    model_adapter_name="policy",
    ref_adapter_name="reference",
)
```

## 11. Performance Optimization Tips

### 11.1 Memory Optimization

1. Use precomputed reference log-probs:
   ```python
   config.precompute_ref_log_probs = True
   ```

2. Enable padding-free training:
   ```python
   config.padding_free = True
   ```

3. Use PEFT adapters:
   ```python
   from peft import LoraConfig
   peft_config = LoraConfig(...)
   ```

### 11.2 Compute Optimization

1. Use Liger kernels:
   ```python
   config.use_liger_loss = True
   ```

2. Reasonable batch size:
   ```python
   config.per_device_train_batch_size = 4  # adjust based on GPU memory
   ```

3. Gradient checkpointing:
   ```python
   config.gradient_checkpointing = True
   ```

## 12. Summary

### 12.1 Advantages of DPO

1. Simplified architecture: fewer components and lower training complexity vs PPO
2. Stable training: avoids RL instability
3. Efficient implementation: concatenated forward and other optimizations
4. Flexible loss functions: supports many combinations

### 12.2 Key Implementation Highlights

1. Concatenated forward: the most important optimization in DPO
2. Diverse loss functions: 15+ supported variants
3. Smart memory management: various memory optimizations
4. Modular design: easy to extend and customize

### 12.3 Fundamental Differences vs PPO

DPO transforms the RL problem into a supervised learning problem via mathematical derivation, fundamentally simplifying the training process. This simplification manifests not only in code but also in the algorithmic philosophy: from "learn to evaluate rewards and optimize policy" to "learn the policy directly from preferences."

DPO's success shows that sometimes simplicity wins: with smart mathematical modeling, we can achieve performance comparable to complex methods while gaining better engineering efficiency and maintainability.