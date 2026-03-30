# FSQ Retrieval Makefile
# Fine-tuning CodeT5+ with FSQ for efficient code retrieval

SHELL := /bin/bash
VERSION ?= 0.0.1
CUDA ?= 0
BATCH_SIZE ?= 32
DDP_BATCH_SIZE ?= 1400
EPOCHS ?= 10
LR ?= 1e-4
FSQ_LEVELS ?= 256
FSQ_DIM ?= 256
RECOVER ?= false
RECOVER_FLAG := $(if $(filter true,$(RECOVER)),--recover,)

# Directories
CHECKPOINT_DIR := checkpoints/$(VERSION)
RESULTS_DIR := results/$(VERSION)

# Export environment (CUDA_VISIBLE_DEVICES from env, default all 4)
CUDA_VISIBLE_DEVICES ?= 0,1,2,3
export CUDA_VISIBLE_DEVICES
export TOKENIZERS_PARALLELISM=false
export HF_HOME=/mnt/ai-data/huggingface
export HF_DATASETS_CACHE=/mnt/ai-data/huggingface/datasets

.PHONY: help install test train train-frozen train-finetune eval eval-baseline clean

help:
	@echo "FSQ Retrieval - Fine-tuning Code Encoders with FSQ"
	@echo ""
	@echo "Usage: make <target> [VERSION=x.x.x] [CUDA=0]"
	@echo ""
	@echo "CodeT5+ Targets:"
	@echo "  train            Train FSQ model (frozen encoder, single GPU)"
	@echo "  train-ddp        Train with PyTorch DDP (multi-GPU)"
	@echo ""
	@echo "UniXcoder Targets (CLS pooling, 768d -> 96d FSQ):"
	@echo "  train-unixcoder-ddp   Train UniXcoder with DDP (4 GPUs, recommended)"
	@echo "  train-unixcoder       Train UniXcoder (single GPU)"
	@echo "  train-unixcoder-quick Quick test (1 epoch, 10K samples)"
	@echo ""
	@echo "Other Targets:"
	@echo "  install          Install dependencies"
	@echo "  test             Run unit tests"
	@echo "  eval             Evaluate on CoIR benchmark"
	@echo "  eval-baseline    Evaluate CodeT5+ baseline"
	@echo "  clean            Remove checkpoints"
	@echo ""
	@echo "Variables:"
	@echo "  VERSION=$(VERSION)"
	@echo "  CUDA=$(CUDA)"
	@echo "  BATCH_SIZE=$(BATCH_SIZE)"
	@echo "  EPOCHS=$(EPOCHS)"
	@echo "  FSQ_LEVELS=$(FSQ_LEVELS)"
	@echo "  UNIXCODER_FSQ_DIM=$(UNIXCODER_FSQ_DIM)  (default 96 for UniXcoder)"
	@echo "  RECOVER=$(RECOVER)  (set true to resume from recovery.pt)"

install:
	pip install -r requirements.txt

test:
	python -m pytest tests/ -v

# Train with frozen encoder (faster, learns FSQ head only)
# Set RECOVER=true to resume from recovery.pt after crash/power outage
train:
	python train.py \
		--version $(VERSION) \
		--batch-size $(BATCH_SIZE) \
		--epochs $(EPOCHS) \
		--lr $(LR) \
		--fsq-levels $(FSQ_LEVELS) \
		--fsq-dim $(FSQ_DIM) \
		--freeze-encoder \
		--output-dir checkpoints \
		$(RECOVER_FLAG)

# Train with encoder fine-tuning (slower, potentially better)
train-finetune:
	python train.py \
		--version $(VERSION) \
		--batch-size $(BATCH_SIZE) \
		--epochs $(EPOCHS) \
		--lr 1e-5 \
		--fsq-levels $(FSQ_LEVELS) \
		--fsq-dim $(FSQ_DIM) \
		--output-dir checkpoints

# Train with DDP across multiple GPUs
# NPROC inferred from CUDA_VISIBLE_DEVICES
NPROC = $(shell echo $(CUDA_VISIBLE_DEVICES) | tr ',' '\n' | wc -l)
MASTER_PORT ?= 29500

train-ddp:
	torchrun --nproc_per_node=$(NPROC) --master_port=$(MASTER_PORT) train.py \
		--ddp \
		--version $(VERSION) \
		--batch-size $(DDP_BATCH_SIZE) \
		--epochs $(EPOCHS) \
		--lr $(LR) \
		--fsq-levels $(FSQ_LEVELS) \
		--fsq-dim $(FSQ_DIM) \
		--freeze-encoder \
		--output-dir checkpoints \
		$(RECOVER_FLAG)

# ===== UniXcoder Training (CLS pooling, 768d encoder) =====
UNIXCODER_ENCODER := microsoft/unixcoder-base
UNIXCODER_FSQ_DIM ?= 96

# Train UniXcoder with DDP (recommended)
train-unixcoder-ddp:
	torchrun --nproc_per_node=$(NPROC) --master_port=$(MASTER_PORT) train.py \
		--ddp \
		--encoder $(UNIXCODER_ENCODER) \
		--pooling cls \
		--version $(VERSION) \
		--batch-size $(DDP_BATCH_SIZE) \
		--epochs $(EPOCHS) \
		--lr $(LR) \
		--fsq-levels $(FSQ_LEVELS) \
		--fsq-dim $(UNIXCODER_FSQ_DIM) \
		--freeze-encoder \
		--output-dir checkpoints \
		$(RECOVER_FLAG)

# Train UniXcoder single GPU (for testing)
train-unixcoder:
	python train.py \
		--encoder $(UNIXCODER_ENCODER) \
		--pooling cls \
		--version $(VERSION) \
		--batch-size $(BATCH_SIZE) \
		--epochs $(EPOCHS) \
		--lr $(LR) \
		--fsq-levels $(FSQ_LEVELS) \
		--fsq-dim $(UNIXCODER_FSQ_DIM) \
		--freeze-encoder \
		--output-dir checkpoints \
		$(RECOVER_FLAG)

# Quick UniXcoder training for testing
train-unixcoder-quick:
	python train.py \
		--encoder $(UNIXCODER_ENCODER) \
		--pooling cls \
		--version $(VERSION) \
		--batch-size $(BATCH_SIZE) \
		--epochs 1 \
		--max-samples 10000 \
		--val-samples 1000 \
		--fsq-levels $(FSQ_LEVELS) \
		--fsq-dim $(UNIXCODER_FSQ_DIM) \
		--freeze-encoder \
		--output-dir checkpoints

# Quick training for testing
train-quick:
	python train.py \
		--version $(VERSION) \
		--batch-size $(BATCH_SIZE) \
		--epochs 1 \
		--max-samples 10000 \
		--val-samples 1000 \
		--fsq-levels $(FSQ_LEVELS) \
		--freeze-encoder \
		--output-dir checkpoints

# Evaluate trained model
eval:
	@if [ ! -f "$(CHECKPOINT_DIR)/best_model.pt" ]; then \
		echo "Error: No checkpoint found at $(CHECKPOINT_DIR)/best_model.pt"; \
		echo "Run 'make train VERSION=$(VERSION)' first"; \
		exit 1; \
	fi
	python eval_coir.py \
		--checkpoint $(CHECKPOINT_DIR)/best_model.pt \
		--output-dir $(RESULTS_DIR) \
		--model-name fsq_v$(VERSION) \
		--fsq-levels $(FSQ_LEVELS) \
		--fsq-dim $(FSQ_DIM) \
		--batch-size $(BATCH_SIZE)

# Evaluate with baseline comparison
eval-compare:
	@if [ ! -f "$(CHECKPOINT_DIR)/best_model.pt" ]; then \
		echo "Error: No checkpoint found at $(CHECKPOINT_DIR)/best_model.pt"; \
		exit 1; \
	fi
	python eval_coir.py \
		--checkpoint $(CHECKPOINT_DIR)/best_model.pt \
		--output-dir $(RESULTS_DIR) \
		--model-name fsq_v$(VERSION) \
		--fsq-levels $(FSQ_LEVELS) \
		--fsq-dim $(FSQ_DIM) \
		--batch-size $(BATCH_SIZE) \
		--compare-baseline

# Evaluate CodeT5+ baseline only
eval-baseline:
	python eval_coir.py \
		--checkpoint "" \
		--output-dir results/baseline \
		--model-name codet5p_baseline \
		--batch-size $(BATCH_SIZE)

# Show training status
status:
	@echo "Version: $(VERSION)"
	@echo "Checkpoint dir: $(CHECKPOINT_DIR)"
	@if [ -d "$(CHECKPOINT_DIR)" ]; then \
		echo ""; \
		echo "Checkpoints:"; \
		ls -la $(CHECKPOINT_DIR)/; \
		echo ""; \
		if [ -f "$(CHECKPOINT_DIR)/metrics.json" ]; then \
			echo "Latest metrics:"; \
			cat $(CHECKPOINT_DIR)/metrics.json; \
		fi; \
	else \
		echo "No checkpoints found"; \
	fi

clean:
	rm -rf checkpoints/$(VERSION)
	rm -rf results/$(VERSION)

clean-all:
	rm -rf checkpoints
	rm -rf results
	rm -rf __pycache__
	rm -rf *.egg-info
