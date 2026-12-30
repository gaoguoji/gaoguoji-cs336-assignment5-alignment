from omegaconf import OmegaConf 
from transformers import AutoTokenizer, AutoModelForCausalLM 
from cs336_alignment.supplement_rlhf_safety.data_utils import Dataset

def build_datasets(cfg: TrainConfig, tokenizer):
    train_dataset = Dataset(
        tokenizer=tokenizer,
        dataset_path=cfg.train_path,
        seq_length=cfg.seq_length,
        shuffle=True,
    )
    val_dataset = Dataset(
        tokenizer=tokenizer,
        dataset_path=cfg.val_path,
        seq_length=cfg.seq_length,
        shuffle=False,
    )
    return train_dataset, val_dataset

def main(): 
    timestamp = time.strftime("%Y%m%d_%H%M%S")
    cfg = OmegaConf.load('cs336_alignment/supplement_rlhf_safety/sft_train_test_conf.yaml')
    
    # #data 
    # ckpt_path = Path(f'/root/autodl-tmp/data/tinystories/train_test_ckpt_{timestamp}') 
    # ckpt_path.mkdir(parents=True, exist_ok=True)
    # train_path = cfg.data.train_path
    # val_path = cfg.data.val_path 
     
    # #train parameters
    # device = torch.device(cfg.train.device if torch.cuda.is_available() else 'cpu')
    # epochs = cfg.train.epochs 
    # train_steps = cfg.train.train_steps 
    # eval_steps = cfg.train.eval_steps
    # batch_size = cfg.train.batch_size 
    # log_interval = cfg.train.log_interval
    # eval_inteval = cfg.train.eval_inteval 
    # ckpt_interval = cfg.train.ckpt_interval

    # #model parameters
    # vocab_size = cfg.model.vocab_size
    # context_length = cfg.model.context_length
    # d_model = cfg.model.d_model
    # num_layers = cfg.model.num_layers
    # num_heads = cfg.model.num_heads
    # d_ff = cfg.model.d_ff
    # rope_theta = cfg.model.rope_theta 

    # #optimizer parameters
    # lr_initial =  cfg.optimizer.lr_initial
    # beta1 =  cfg.optimizer.beta1
    # beta2 =  cfg.optimizer.beta2 
    # eps =  cfg.optimizer.eps
    # weight_decay =  cfg.optimizer.weight_decay

    # lr_min =  cfg.optimizer.lr_min
    # lr_max =  cfg.optimizer.lr_max 
    # lr_warmup_steps =  cfg.optimizer.lr_warmup_steps
    # lr_cosine_cycle_steps =  cfg.optimizer.lr_cosine_cycle_steps

    # grad_clip_norm =  cfg.optimizer.grad_clip_norm  

    # run = swanlab.init(project="cs336_basics_tinystories_train", 
    #             workspace="gaoguoji",
    #              config = {
    #             # Experiment
    #             "experiment_name": f"tinystories_train_test_{timestamp}",
    #             "total_tokens_processed": 327_680_000,
                
    #             # Data
    #             "train_data_path": train_path,
    #             "valid_data_path": val_path,

    #             # Model
    #             "vocab_size": vocab_size,
    #             "context_length": context_length,
    #             "d_model": d_model,
    #             "d_ff": d_ff,
    #             "n_layers": num_layers,
    #             "n_heads": num_heads,
    #             "rope_theta": rope_theta,

    #             # Training
    #             "epochs": epochs,
    #             "train_steps": train_steps, 
    #             "eval_steps": eval_steps,
    #             "batch_size": batch_size, # Adjust based on your GPU memory 
    #             "log_interval": log_interval,
    #             "val_interval": eval_inteval,

    #             # "learning_rate": 3e-5,
    #             #学习率退火相关参数
    #             "lr_max": lr_max,
    #             "lr_min": lr_min,
    #             "lr_warmup_steps": lr_warmup_steps,
    #             "lr_cosine_cycle_steps": lr_cosine_cycle_steps,

    #             #优化器相关参数
    #             "lr_initial": lr_initial,
    #             "weight_decay": weight_decay,
    #             "beta1": beta1,
    #             "beta2": beta2,
    #             "eps": beta2,

    #             #梯度裁剪
    #             "grad_clip_norm": grad_clip_norm,

                
    #             #Checkpoint
    #             "checkpoint_interval": ckpt_interval,
    #             "checkpoint_dir": str(ckpt_path),
    #         }
    #         ) 

    tokenizer = AutoTokenizer.from_pretrained(cfg.model_name_or_path)
    model_kwargs = {"dtype": torch.bfloat16}
    if cfg.use_flash_attn:
        model_kwargs["attn_implementation"] = "flash_attention_2"

    model = AutoModelForCausalLM.from_pretrained(cfg.model_name_or_path, **model_kwargs)
    model.to(device)
    model.train() 
    def build_datasets(cfg: TrainConfig, tokenizer):
    train_dataset = Dataset(
        tokenizer=tokenizer,
        dataset_path=cfg.train_path,
        seq_length=cfg.seq_length,
        shuffle=True,
    )
    val_dataset = Dataset(
        tokenizer=tokenizer,
        dataset_path=cfg.val_path,
        seq_length=cfg.seq_length,
        shuffle=False,
    )
    return train_dataset, val_dataset

    train_data = np.memmap(train_path, dtype=np.uint16, mode='r') 
    val_data = np.memmap(val_path, dtype=np.uint16, mode='r')
    # X, label =  data_load(val_data, 1, 20, device) 
    # print (X, label) 


    model = TransformerLm(**cfg.model).to(device) 
    optimizer = AdamW(model.parameters(), lr_initial, (beta1, beta2), eps, weight_decay) 

    start_time = time.time()
    for iter in tqdm(range(0, train_steps), desc='training'): 
        lr = cosine_annealing_schedule(iter, lr_warmup_steps, lr_cosine_cycle_steps, lr_min, lr_max)
        X, label = data_load(train_data, batch_size, context_length, device) 

        model.train()
        logits = model(X)
        loss = cross_entropy(logits, label) 

        for group in optimizer.param_groups:
            group['lr'] = lr
        optimizer.zero_grad() 
        loss.backward() 

        grad_norm = l2_norm_clip(model.parameters(), grad_clip_norm) 

        optimizer.step() 

        if iter % log_interval == 0 or iter == train_steps - 1:
            run.log({'train/loss': loss.item(), 
                     'train/ppl': loss.exp().item(),
                     'train/lr': lr,
                     'train/grad_norm': grad_norm}, step = iter) 
            duration = time.time() - start_time
            tqdm.write(f"Iter {iter}: Train loss={loss.item():.4f}, LR={lr:.6f}, Time={duration:.2f}s")
        if iter > 0 and (iter % eval_inteval == 0 or iter == train_steps - 1):
            model.eval() 
            eval_metrics = evalue(model, eval_steps, val_data, batch_size, context_length, device) 
            tqdm.write(f"Iter {iter}: Val loss={eval_metrics['eval/loss']:.4f}")
            run.log(eval_metrics, step = iter) 
        if iter > train_steps // 4 * 3 and (iter % ckpt_interval == 0 or iter == train_steps - 1): 
            tqdm.write(f'Iter {iter}: saving ckpt ...')
            save_checkpoint(model, optimizer, iter, ckpt_path / f'ckpt_step{iter}.pt')   
            tqdm.write('saving competed')  
    tqdm.write("Training finished.")
    #print(model.layers[0].attn.q_proj.weight.shape)
    return



if __name__ == '__main__':
    main() 