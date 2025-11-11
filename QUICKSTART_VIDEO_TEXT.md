# Quick Start Guide - Video-Text Emotion Recognition

This guide will help you quickly get started with training the Video-Text emotion recognition model using TimeSformer and BERT with Optuna hyperparameter optimization.

## 📋 Prerequisites Checklist

- ✅ Python 3.8+ installed
- ✅ CUDA-capable GPU (recommended, but CPU works too)
- ✅ At least 16GB RAM
- ✅ 10GB+ free disk space

## 🚀 Quick Start (3 Steps)

### Step 1: Install Dependencies (~ 2 minutes)

```bash
cd "d:\NSU SEMESTER\10th Semester\CSE499B(RTK)\empathetic-detection-main"
python install_requirements_video_text.py
```

### Step 2: Verify Setup (~ 1 minute)

```bash
python test_setup.py
```

You should see:
```
✓ ALL TESTS PASSED!
```

### Step 3: Start Training

```bash
python train_video_new_file.py
```

That's it! The training will start automatically.

## 📊 What to Expect

### Phase 1: Hyperparameter Optimization (~ 5-10 hours)
- Optuna will test 20 different hyperparameter combinations
- Each trial trains for 10 epochs
- Best configuration is selected automatically
- Progress is logged to `optuna_optimization.log`

Example output:
```
Trial 0 parameters:
Learning Rate: 5.23e-05
Batch Size: 8
Dropout Rate: 0.32
...

Epoch 1/10
Training: 100%|████████| 1000/1000 [05:23<00:00]
Val Acc: 0.7123
```

### Phase 2: Final Training (~ 10-15 hours)
- Trains with best hyperparameters found
- Trains for 20 epochs
- Saves best model and checkpoints
- Generates evaluation plots

Example output:
```
TRAINING BEST MODEL WITH OPTIMIZED HYPERPARAMETERS
Best parameters: {'learning_rate': 5.23e-05, 'batch_size': 8, ...}

Epoch 1/20
Train Acc: 0.7543
Val Acc: 0.7123
✓ Saved best model
```

## 📁 Output Files

After training completes, you'll find in `checkpoints_video_text/`:

1. **Model Checkpoints**
   - `best_model_acc_X.XXXX_f1_X.XXXX.pth` - Best model
   - `checkpoint_epoch_X.pth` - Periodic checkpoints

2. **Results**
   - `final_results.json` - Complete metrics
   - `confusion_matrix.png` - Confusion matrix visualization
   - `training_history.png` - Loss and accuracy plots

3. **Optuna Reports**
   - `optuna_study_results.csv` - All trial results
   - `optuna_optimization_history.html` - Interactive visualization
   - `optuna_param_importances.html` - Parameter importance

## ⚙️ Customization

### Quick Settings

Edit `config_video_text.py` to change:

```python
# For faster testing (lower quality)
N_TRIALS = 5          # Reduce from 20
OPTIMIZATION_EPOCHS = 3  # Reduce from 10
FINAL_EPOCHS = 10     # Reduce from 20

# For better results (longer training)
N_TRIALS = 50         # Increase from 20
FINAL_EPOCHS = 30     # Increase from 20
```

### Advanced Settings

Edit `train_video_new_file.py` directly to modify:
- Model architecture
- Loss functions
- Data augmentation
- Hyperparameter search space

## 🐛 Troubleshooting

### Problem: Out of Memory Error

**Solution 1**: Reduce batch size in the hyperparameter search space

Edit `train_video_new_file.py`, line ~461:
```python
batch_size = trial.suggest_categorical('batch_size', [2, 4])  # Changed from [4, 8, 16]
```

**Solution 2**: Reduce number of frames

Edit line ~464:
```python
num_frames = trial.suggest_categorical('num_frames', [4, 8])  # Changed from [8, 16]
```

### Problem: Slow Training

**Solutions**:
1. Reduce number of trials: `N_TRIALS = 5` in config
2. Use fewer frames: `num_frames = 4`
3. Reduce max_length: `max_length = 64`
4. Use CPU only if GPU is slower: Remove `.to(device)` calls

### Problem: Model Not Learning

**Solutions**:
1. Increase number of epochs: `FINAL_EPOCHS = 30`
2. Try different learning rate range in `objective()` function
3. Disable class balancing (remove weight in `CrossEntropyLoss`)
4. Check data loading (verify video paths in JSON files)

### Problem: Video Loading Errors

**Check**:
1. Video files exist: Look in `data/video_v5_0/`
2. Paths are correct in JSON files
3. Videos are readable: Try opening one with VLC/media player

**Fix**: Update video paths in JSON if needed

### Problem: CUDA Out of Memory

**Solution**: Add gradient accumulation

Edit the training loop to accumulate gradients:
```python
# Instead of updating every batch, accumulate over N batches
accumulation_steps = 4
if batch_idx % accumulation_steps == 0:
    optimizer.step()
    optimizer.zero_grad()
```

## 📈 Monitoring Progress

### Real-time Monitoring

Watch the terminal output for:
- Current epoch progress
- Loss values (should decrease)
- Accuracy (should increase)
- Best model saves

### Log Files

1. **Console**: Real-time progress
2. **optuna_optimization.log**: Detailed optimization log
3. **Checkpoints directory**: Saved models and plots

### TensorBoard (Optional)

Add TensorBoard logging:
```python
from torch.utils.tensorboard import SummaryWriter
writer = SummaryWriter('runs/video_text_training')
writer.add_scalar('Loss/train', train_loss, epoch)
```

Then view:
```bash
tensorboard --logdir=runs
```

## 🎯 Expected Results

### Good Results
- Test Accuracy: 75-85%
- Test F1 Score: 0.75-0.85
- Training completes without errors
- Confusion matrix shows clear diagonal pattern

### Excellent Results
- Test Accuracy: 85-92%
- Test F1 Score: 0.85-0.92
- Balanced per-class performance

### If Results Are Poor (<70%)
1. Increase training epochs
2. Try more Optuna trials
3. Check data quality (videos and labels)
4. Adjust hyperparameter search ranges
5. Try different model architectures

## 💡 Tips for Best Results

1. **Data Quality**: Ensure videos are clear and labels are correct
2. **Patience**: Full training takes 15-25 hours total
3. **Hardware**: GPU significantly faster than CPU
4. **Monitoring**: Check logs regularly for issues
5. **Experimentation**: Try different settings if results are poor

## 🔄 Resume Training

To resume from a checkpoint:

```python
checkpoint = torch.load('checkpoints_video_text/checkpoint_epoch_10.pth')
model.load_state_dict(checkpoint['model_state_dict'])
optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
start_epoch = checkpoint['epoch']
```

## 📧 Support

If you encounter issues:
1. Check the troubleshooting section above
2. Review `optuna_optimization.log` for detailed errors
3. Verify setup with `python test_setup.py`
4. Check GitHub issues for similar problems

## 🎓 Understanding the Process

### Optuna Optimization
- **Purpose**: Find best hyperparameters automatically
- **Method**: Tries different combinations, learns which work best
- **Output**: Best learning rate, batch size, etc.

### TimeSformer + BERT
- **TimeSformer**: Processes video frames to understand visual emotions
- **BERT**: Processes dialogue text to understand language cues
- **Fusion**: Combines both for better emotion recognition

### Why It Works
- Videos show facial expressions, body language
- Text shows emotional words, context
- Together they provide rich information for emotion detection

## 📚 Next Steps

After successful training:
1. Evaluate on test set (automatic)
2. Analyze per-class performance
3. Review confusion matrix
4. Try on new videos/text
5. Fine-tune if needed

## ✅ Success Checklist

- [ ] Dependencies installed
- [ ] Setup test passed
- [ ] Training started without errors
- [ ] Optuna completed some trials
- [ ] Best model saved
- [ ] Final evaluation completed
- [ ] Results look reasonable

---

**Happy Training! 🚀**

For detailed documentation, see `README_VIDEO_TEXT_TRAINING.md`
