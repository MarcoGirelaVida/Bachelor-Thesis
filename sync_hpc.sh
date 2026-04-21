#!/bin/bash

# ==============================================================================
# HPC <-> LOCAL SYNC SCRIPT
# ==============================================================================
# This script should be run from your LOCAL PC.
# 1. Protects your AI memory (~/.gemini/antigravity)
# 2. Syncs your code and MLflow artifacts
# 3. Allows you to work without "WIP" commits
# ==============================================================================

# --- CONFIGURATION ---
HPC_HOST="ngpu.ugr.es"         # Change this to your SSH alias in ~/.ssh/config
HPC_USER="mgirela"
HPC_PROJECT_DIR="/mnt/homeGPU/mgirela/TFG"
HPC_AI_DIR="/home/mgirela/.gemini/antigravity"

LOCAL_PROJECT_DIR="$(cd "$(dirname "$0")" && pwd)"
LOCAL_AI_DIR="$HOME/.gemini/antigravity"

EXCLUDE_FILE="$LOCAL_PROJECT_DIR/.sync_exclude"

# --- UTILS ---
log() { echo -e "\033[1;34m[SYNC]\033[0m $1"; }
err() { echo -e "\033[1;31m[ERROR]\033[0m $1"; exit 1; }

usage() {
    echo "Usage: $0 {pull|push|mlflow} [--dry-run]"
    echo ""
    echo "Commands:"
    echo "  pull      HPC -> Local (Sync code + AI history)"
    echo "  push      Local -> HPC (Sync code + AI history)"
    echo "  mlflow    Pull from HPC and start local MLflow UI"
    exit 1
}

# --- EXECUTION ---
[[ -z "$1" ]] && usage

MODE=$1
DRY_RUN=""
[[ "$2" == "--dry-run" ]] && DRY_RUN="--dry-run" && log "DRY RUN MODE ENABLED"

# Function to run rsync
do_sync() {
    local src=$1
    local dest=$2
    local extra_args=$3
    log "Syncing $src -> $dest"
    rsync -avz --delete $DRY_RUN $extra_args "$src/" "$dest/" || err "Sync failed"
}

case $MODE in
    pull)
        # Sync AI History
        do_sync "$HPC_USER@$HPC_HOST:$HPC_AI_DIR" "$LOCAL_AI_DIR" ""
        # Sync Project (using exclude file)
        do_sync "$HPC_USER@$HPC_HOST:$HPC_PROJECT_DIR" "$LOCAL_PROJECT_DIR" "--exclude-from=$EXCLUDE_FILE"
        ;;
    
    push)
        # Sync AI History
        do_sync "$LOCAL_AI_DIR" "$HPC_USER@$HPC_HOST:$HPC_AI_DIR" ""
        # Sync Project
        # Sync Project (Exclude mlruns from push to protect HPC path integrity)
        do_sync "$LOCAL_PROJECT_DIR" "$HPC_USER@$HPC_HOST:$HPC_PROJECT_DIR" "--exclude-from=$EXCLUDE_FILE --exclude=experiments/mlruns/"
        ;;

    mlflow)
        log "Pulling latest MLflow artifacts..."
        # Just pull MLflow and project
        do_sync "$HPC_USER@$HPC_HOST:$HPC_PROJECT_DIR/experiments/mlruns" "$LOCAL_PROJECT_DIR/experiments/mlruns" ""
        
        log "Patching MLflow paths for local viewing..."
        # MLflow meta.yaml stores absolute paths. We fix them to point to your local project.
        find "$LOCAL_PROJECT_DIR/experiments/mlruns" -name "meta.yaml" -exec sed -i "s|file://$HPC_PROJECT_DIR|file://$LOCAL_PROJECT_DIR|g" {} +
        
        log "Starting local MLflow UI..."
        pixi run mlflow ui --backend-store-uri "$LOCAL_PROJECT_DIR/experiments/mlruns" --port 5010
        ;;

    *)
        usage
        ;;
esac

log "Success!"
