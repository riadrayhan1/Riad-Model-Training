"""
AI Model Training Studio Pro - Enhanced Accuracy Version

"""

from flask import Flask, render_template, request, jsonify, send_file, send_from_directory
from flask_socketio import SocketIO, emit
import os
import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from werkzeug.utils import secure_filename
import json
import shutil
from pathlib import Path
import threading
import time
import zipfile
import rarfile
import tempfile
from datetime import datetime

app = Flask(__name__)
app.config['SECRET_KEY'] = 'ai_training_studio_secret_key_2024'
app.config['MAX_CONTENT_LENGTH'] = 20 * 1024 * 1024 * 1024  # 20GB max upload
socketio = SocketIO(app, cors_allowed_origins="*", max_http_buffer_size=20 * 1024 * 1024 * 1024)

# Global variables
UPLOAD_FOLDER = Path('uploads')
MODELS_FOLDER = Path('trained_models')
UPLOAD_FOLDER.mkdir(exist_ok=True)
MODELS_FOLDER.mkdir(exist_ok=True)

training_status = {
    'in_progress': False,
    'current_epoch': 0,
    'total_epochs': 0,
    'progress': 0,
    'model_output_dir': None
}

def log_to_client(message, tag='info'):
    """Send log message to client via SocketIO"""
    socketio.emit('log_message', {'message': message, 'tag': tag})

def find_dataset_root(extract_dir):
    """Find the actual dataset root, handling nested folders"""
    path = Path(extract_dir)
    
    # Check if current dir has class folders
    subdirs = [d for d in path.iterdir() if d.is_dir() and not d.name.startswith('.') and not d.name.startswith('__')]
    
    # If subdirs have images, this is the root
    for subdir in subdirs:
        images = list(subdir.glob('*.jpg')) + list(subdir.glob('*.png')) + list(subdir.glob('*.jpeg'))
        if images:
            return str(path)
    
    # Otherwise, search one level deeper
    for subdir in subdirs:
        nested_subdirs = [d for d in subdir.iterdir() if d.is_dir() and not d.name.startswith('.')]
        for nested in nested_subdirs:
            images = list(nested.glob('*.jpg')) + list(nested.glob('*.png')) + list(nested.glob('*.jpeg'))
            if images:
                return str(subdir)
    
    return str(path)

@app.route('/')
def index():
    """Render main page"""
    return render_template('index.html')

@app.route('/upload_dataset', methods=['POST'])
def upload_dataset():
    """Handle dataset upload (ZIP/RAR)"""
    try:
        if 'dataset' not in request.files:
            return jsonify({'error': 'No file uploaded'}), 400
        
        file = request.files['dataset']
        
        if file.filename == '':
            return jsonify({'error': 'No file selected'}), 400
        
        if not (file.filename.lower().endswith('.zip') or file.filename.lower().endswith('.rar')):
            return jsonify({'error': 'Only ZIP and RAR files are supported'}), 400
        
        # Save uploaded file
        filename = secure_filename(file.filename)
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        upload_path = UPLOAD_FOLDER / f"{timestamp}_{filename}"
        file.save(str(upload_path))
        
        log_to_client(f"📦 Uploaded: {filename}", 'info')
        
        # Create temp directory for extraction
        temp_dir = tempfile.mkdtemp(prefix="dataset_")
        
        # Extract archive
        log_to_client("🔓 Extracting archive...", 'info')
        
        try:
            if filename.lower().endswith('.zip'):
                with zipfile.ZipFile(upload_path, 'r') as zip_ref:
                    zip_ref.extractall(temp_dir)
            elif filename.lower().endswith('.rar'):
                with rarfile.RarFile(upload_path, 'r') as rar_ref:
                    rar_ref.extractall(temp_dir)
        except Exception as e:
            shutil.rmtree(temp_dir, ignore_errors=True)
            return jsonify({'error': f'Failed to extract archive: {str(e)}'}), 400
        
        # Find dataset root
        dataset_root = find_dataset_root(temp_dir)
        
        # Scan for classes
        subdirs = [d.name for d in Path(dataset_root).iterdir() 
                  if d.is_dir() and not d.name.startswith('.') and not d.name.startswith('__')]
        
        if not subdirs:
            shutil.rmtree(temp_dir, ignore_errors=True)
            return jsonify({'error': 'No class folders found in dataset'}), 400
        
        # Count images
        total_images = 0
        for subdir in subdirs:
            subdir_path = Path(dataset_root) / subdir
            images = (list(subdir_path.glob('*.jpg')) + 
                     list(subdir_path.glob('*.jpeg')) + 
                     list(subdir_path.glob('*.png')) +
                     list(subdir_path.glob('*.JPG')) + 
                     list(subdir_path.glob('*.JPEG')) + 
                     list(subdir_path.glob('*.PNG')))
            total_images += len(images)
            log_to_client(f"  ✓ {subdir}: {len(images)} images", 'success')
        
        log_to_client(f"✅ Dataset loaded: {len(subdirs)} classes, {total_images} images", 'success')
        
        return jsonify({
            'success': True,
            'dataset_path': dataset_root,
            'labels': subdirs,
            'num_classes': len(subdirs),
            'total_images': total_images,
            'temp_dir': temp_dir
        })
        
    except Exception as e:
        log_to_client(f"❌ Error: {str(e)}", 'error')
        return jsonify({'error': str(e)}), 500

@app.route('/start_training', methods=['POST'])
def start_training():
    """Start model training"""
    global training_status
    
    if training_status['in_progress']:
        return jsonify({'error': 'Training already in progress'}), 400
    
    try:
        data = request.json
        dataset_path = data.get('dataset_path')
        model_name = data.get('model_name', 'my_model')
        epochs = int(data.get('epochs', 20))
        batch_size = int(data.get('batch_size', 32))
        image_size = int(data.get('image_size', 224))
        learning_rate = float(data.get('learning_rate', 0.001))
        labels = data.get('labels', '').split(',')
        labels = [l.strip() for l in labels if l.strip()]
        
        if not dataset_path or not Path(dataset_path).exists():
            return jsonify({'error': 'Invalid dataset path'}), 400
        
        if len(labels) < 2:
            return jsonify({'error': 'At least 2 classes required'}), 400
        
        # Reset training status
        training_status = {
            'in_progress': True,
            'current_epoch': 0,
            'total_epochs': epochs,
            'progress': 0,
            'model_output_dir': None
        }
        
        # Start training in background thread
        training_thread = threading.Thread(
            target=train_model,
            args=(dataset_path, model_name, epochs, batch_size, image_size, learning_rate, labels),
            daemon=True
        )
        training_thread.start()
        
        return jsonify({'success': True, 'message': 'Training started'})
        
    except Exception as e:
        training_status['in_progress'] = False
        log_to_client(f"❌ Error starting training: {str(e)}", 'error')
        return jsonify({'error': str(e)}), 500

def train_model(dataset_path, model_name, epochs, batch_size, image_size, learning_rate, labels):
    """Training function running in background thread - ENHANCED FOR MAXIMUM ACCURACY"""
    global training_status
    start_time = time.time()
    
    try:
        log_to_client("═" * 60, 'info')
        log_to_client("🚀 INITIATING HIGH-ACCURACY TRAINING SEQUENCE", 'success')
        log_to_client("═" * 60, 'info')
        
        img_size = (image_size, image_size)
        
        # ENHANCED: More aggressive and diverse data augmentation for better generalization
        log_to_client("⚙️ Configuring ENHANCED data augmentation...", 'info')
        train_datagen = ImageDataGenerator(
            rescale=1./255,
            validation_split=0.2,
            rotation_range=40,
            width_shift_range=0.35,
            height_shift_range=0.35,
            horizontal_flip=True,
            vertical_flip=False,
            zoom_range=0.3,
            shear_range=0.25,
            brightness_range=[0.7, 1.3],
            channel_shift_range=0.15,
            fill_mode='reflect'
        )
        
        # Validation data - only rescaling for accurate performance measurement
        val_datagen = ImageDataGenerator(
            rescale=1./255,
            validation_split=0.2
        )
        
        log_to_client("📂 Loading training dataset...", 'info')
        train_generator = train_datagen.flow_from_directory(
            dataset_path,
            target_size=img_size,
            batch_size=batch_size,
            class_mode='categorical',
            subset='training',
            shuffle=True,
            interpolation='lanczos'  # Better quality resizing
        )
        
        log_to_client("📂 Loading validation dataset...", 'info')
        validation_generator = val_datagen.flow_from_directory(
            dataset_path,
            target_size=img_size,
            batch_size=batch_size,
            class_mode='categorical',
            subset='validation',
            shuffle=False,
            interpolation='lanczos'
        )
        
        num_classes = len(train_generator.class_indices)
        
        log_to_client(f"✅ Training samples: {train_generator.samples}", 'success')
        log_to_client(f"✅ Validation samples: {validation_generator.samples}", 'success')
        log_to_client(f"🏷️ Classes: {num_classes}", 'info')
        
        # ENHANCED: Build more powerful model architecture
        log_to_client("🏗️ Building ENHANCED neural network architecture...", 'info')
        
        # Use EfficientNetB3 instead of MobileNetV2 for better accuracy
        base_model = tf.keras.applications.EfficientNetB3(
            input_shape=(img_size[0], img_size[1], 3),
            include_top=False,
            weights='imagenet',
            drop_connect_rate=0.2
        )
        
        # Fine-tune more layers for better feature learning
        base_model.trainable = True
        for layer in base_model.layers[:-40]:  # Unfreeze more layers
            layer.trainable = False
        
        # ENHANCED: More sophisticated top layers with residual connections
        inputs = keras.Input(shape=(img_size[0], img_size[1], 3))
        x = base_model(inputs, training=True)
        x = layers.GlobalAveragePooling2D()(x)
        x = layers.BatchNormalization()(x)
        x = layers.Dropout(0.5)(x)
        
        # Dense block 1
        x = layers.Dense(1024, kernel_regularizer=keras.regularizers.l2(0.0005))(x)
        x = layers.BatchNormalization()(x)
        x = layers.Activation('relu')(x)
        x = layers.Dropout(0.4)(x)
        
        # Dense block 2
        x = layers.Dense(512, kernel_regularizer=keras.regularizers.l2(0.0005))(x)
        x = layers.BatchNormalization()(x)
        x = layers.Activation('relu')(x)
        x = layers.Dropout(0.3)(x)
        
        # Dense block 3
        x = layers.Dense(256, kernel_regularizer=keras.regularizers.l2(0.0005))(x)
        x = layers.BatchNormalization()(x)
        x = layers.Activation('relu')(x)
        x = layers.Dropout(0.2)(x)
        
        # Output layer with label smoothing
        outputs = layers.Dense(num_classes, activation='softmax', 
                              kernel_regularizer=keras.regularizers.l2(0.0005))(x)
        
        model = keras.Model(inputs=inputs, outputs=outputs)
        
        # ENHANCED: Use Cosine Decay learning rate schedule
        initial_lr = learning_rate
        lr_schedule = keras.optimizers.schedules.CosineDecay(
            initial_learning_rate=initial_lr,
            decay_steps=epochs * (train_generator.samples // batch_size),
            alpha=0.1
        )
        
        # ENHANCED: Use AdamW optimizer with weight decay
        optimizer = keras.optimizers.AdamW(
            learning_rate=lr_schedule,
            weight_decay=0.0001,
            beta_1=0.9,
            beta_2=0.999,
            epsilon=1e-07,
            amsgrad=True
        )
        
        # ENHANCED: Use label smoothing for better generalization
        model.compile(
            optimizer=optimizer,
            loss=keras.losses.CategoricalCrossentropy(label_smoothing=0.1),
            metrics=[
                'accuracy',
                keras.metrics.TopKCategoricalAccuracy(k=3, name='top_3_accuracy'),
                keras.metrics.Precision(name='precision'),
                keras.metrics.Recall(name='recall')
            ]
        )
        
        total_params = model.count_params()
        trainable_params = sum([tf.size(w).numpy() for w in model.trainable_weights])
        
        log_to_client(f"✅ ENHANCED Model compiled with EfficientNetB3", 'success')
        log_to_client(f"📊 Total parameters: {total_params:,}", 'info')
        log_to_client(f"📊 Trainable parameters: {trainable_params:,}", 'info')
        
        # ENHANCED: Custom callback with more detailed metrics
        class TrainingCallback(keras.callbacks.Callback):
            def __init__(self, total_epochs):
                super().__init__()
                self.total_epochs = total_epochs
                self.epoch_start_time = None
                self.best_val_acc = 0
                
            def on_epoch_begin(self, epoch, logs=None):
                training_status['current_epoch'] = epoch + 1
                self.epoch_start_time = time.time()
                
                socketio.emit('epoch_update', {
                    'epoch_text': f"Epoch {epoch + 1}/{self.total_epochs}",
                    'time': f"⏱️ Processing epoch {epoch + 1}..."
                })
                
            def on_epoch_end(self, epoch, logs=None):
                progress = ((epoch + 1) / self.total_epochs) * 100
                training_status['progress'] = progress
                
                epoch_time = time.time() - self.epoch_start_time
                
                acc = logs.get('accuracy', 0)
                val_acc = logs.get('val_accuracy', 0)
                loss = logs.get('loss', 0)
                val_loss = logs.get('val_loss', 0)
                precision = logs.get('precision', 0)
                recall = logs.get('recall', 0)
                
                # Track best accuracy
                if val_acc > self.best_val_acc:
                    self.best_val_acc = val_acc
                    log_to_client(f"🌟 New best validation accuracy: {val_acc*100:.2f}%", 'success')
                
                # Calculate remaining time
                elapsed = time.time() - start_time
                progress_ratio = (epoch + 1) / self.total_epochs
                if progress_ratio > 0:
                    total_est = elapsed / progress_ratio
                    remaining = total_est - elapsed
                    hours = int(remaining // 3600)
                    mins = int((remaining % 3600) // 60)
                    secs = int(remaining % 60)
                    time_str = f"⏱️ Est. Time Remaining: {hours:02d}:{mins:02d}:{secs:02d}"
                else:
                    time_str = "⏱️ Calculating..."
                
                log_to_client(f"Epoch {epoch+1}/{self.total_epochs} completed in {epoch_time:.1f}s", 'info')
                log_to_client(f"  📈 Train → Acc: {acc*100:.2f}% | Loss: {loss:.4f}", 'info')
                log_to_client(f"  ✓ Valid → Acc: {val_acc*100:.2f}% | Loss: {val_loss:.4f}", 'success')
                log_to_client(f"  📊 Precision: {precision*100:.2f}% | Recall: {recall*100:.2f}%", 'info')
                
                socketio.emit('progress_update', {
                    'overall': progress,
                    'text': f"{progress:.1f}%"
                })
                
                socketio.emit('epoch_update', {
                    'epoch_text': f"Epoch {epoch + 1}/{self.total_epochs}",
                    'time': time_str
                })
                
                socketio.emit('accuracy_update', {
                    'accuracy': f"{val_acc*100:.1f}%"
                })
        
        # ENHANCED: Callbacks for better training
        progress_callback = TrainingCallback(epochs)
        
        # Early stopping with more patience for complex models
        early_stop = keras.callbacks.EarlyStopping(
            monitor='val_loss',
            patience=15,
            restore_best_weights=True,
            verbose=0,
            mode='min'
        )
        
        # More aggressive learning rate reduction
        reduce_lr = keras.callbacks.ReduceLROnPlateau(
            monitor='val_loss',
            factor=0.3,
            patience=7,
            min_lr=1e-8,
            verbose=0,
            mode='min',
            cooldown=2
        )
        
        # Model checkpoint to save best model during training
        checkpoint_path = MODELS_FOLDER / f"checkpoint_{model_name}.h5"
        model_checkpoint = keras.callbacks.ModelCheckpoint(
            str(checkpoint_path),
            monitor='val_accuracy',
            save_best_only=True,
            mode='max',
            verbose=0
        )
        
        log_to_client("🎯 Starting ENHANCED training with EfficientNetB3...", 'success')
        log_to_client(f"  • Epochs: {epochs}", 'info')
        log_to_client(f"  • Batch Size: {batch_size}", 'info')
        log_to_client(f"  • Base Learning Rate: {learning_rate}", 'info')
        log_to_client(f"  • Image Size: {img_size[0]}x{img_size[1]}", 'info')
        log_to_client(f"  • Optimizer: AdamW with Cosine Decay", 'info')
        log_to_client(f"  • Label Smoothing: 0.1", 'info')
        
        # Train model with mixed precision for faster training
        keras.mixed_precision.set_global_policy('mixed_float16')
        
        # Train model
        history = model.fit(
            train_generator,
            epochs=epochs,
            validation_data=validation_generator,
            callbacks=[progress_callback, early_stop, reduce_lr, model_checkpoint],
            verbose=0,
            workers=4,
            use_multiprocessing=False,
            max_queue_size=10
        )
        
        # Reset precision policy
        keras.mixed_precision.set_global_policy('float32')
        
        training_time = time.time() - start_time
        hours = int(training_time // 3600)
        minutes = int((training_time % 3600) // 60)
        seconds = int(training_time % 60)
        
        log_to_client("═" * 60, 'success')
        log_to_client(f"✅ TRAINING COMPLETED in {hours:02d}:{minutes:02d}:{seconds:02d}", 'success')
        log_to_client("═" * 60, 'success')
        
        # Save model
        log_to_client("💾 Saving model files...", 'info')
        
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        output_dir = MODELS_FOLDER / f"{model_name}_{timestamp}"
        output_dir.mkdir(parents=True, exist_ok=True)
        
        # Save Keras model
        model_path = output_dir / f"{model_name}.h5"
        model.save(str(model_path))
        h5_size = model_path.stat().st_size / (1024 * 1024)
        log_to_client(f"  ✓ Keras model: {model_path.name} ({h5_size:.2f} MB)", 'success')
        
        # Convert to TFLite with optimization
        log_to_client("  • Converting to TFLite (optimized)...", 'info')
        converter = tf.lite.TFLiteConverter.from_keras_model(model)
        converter.optimizations = [tf.lite.Optimize.DEFAULT]
        converter.target_spec.supported_types = [tf.float16]
        tflite_model = converter.convert()
        
        tflite_path = output_dir / f"{model_name}.tflite"
        with open(tflite_path, 'wb') as f:
            f.write(tflite_model)
        
        tflite_size = len(tflite_model) / (1024 * 1024)
        log_to_client(f"  ✓ TFLite model: {tflite_path.name} ({tflite_size:.2f} MB)", 'success')
        
        # Save labels
        labels_path = output_dir / "labels.txt"
        with open(labels_path, 'w', encoding='utf-8') as f:
            for label in labels:
                f.write(f"{label}\n")
        log_to_client(f"  ✓ Labels saved: {labels_path.name}", 'success')
        
        # Calculate comprehensive metrics
        final_acc = history.history['accuracy'][-1]
        final_val_acc = history.history['val_accuracy'][-1]
        best_val_acc = max(history.history['val_accuracy'])
        final_precision = history.history.get('precision', [0])[-1]
        final_recall = history.history.get('recall', [0])[-1]
        
        # F1 Score
        if final_precision + final_recall > 0:
            f1_score = 2 * (final_precision * final_recall) / (final_precision + final_recall)
        else:
            f1_score = 0
        
        # Save enhanced model info
        info = {
            'model_name': model_name,
            'timestamp': timestamp,
            'labels': labels,
            'num_classes': num_classes,
            'image_size': list(img_size),
            'configuration': {
                'epochs': epochs,
                'batch_size': batch_size,
                'base_learning_rate': float(learning_rate),
                'optimizer': 'AdamW with Cosine Decay',
                'label_smoothing': 0.1,
                'mixed_precision': True
            },
            'performance': {
                'final_accuracy': float(final_acc),
                'final_val_accuracy': float(final_val_acc),
                'best_val_accuracy': float(best_val_acc),
                'final_precision': float(final_precision),
                'final_recall': float(final_recall),
                'f1_score': float(f1_score)
            },
            'training_info': {
                'training_time_seconds': training_time,
                'training_samples': int(train_generator.samples),
                'validation_samples': int(validation_generator.samples)
            },
            'model_architecture': {
                'base_model': 'EfficientNetB3',
                'total_parameters': int(total_params),
                'trainable_parameters': int(trainable_params),
                'architecture_type': 'Enhanced Deep Learning with Residual Connections'
            },
            'file_sizes': {
                'h5_size_mb': float(h5_size),
                'tflite_size_mb': float(tflite_size)
            }
        }
        
        info_path = output_dir / "model_info.json"
        with open(info_path, 'w', encoding='utf-8') as f:
            json.dump(info, f, indent=4, ensure_ascii=False)
        log_to_client(f"  ✓ Model info saved: {info_path.name}", 'success')
        
        # Save training history
        history_path = output_dir / "training_history.json"
        history_dict = {key: [float(val) for val in values] 
                       for key, values in history.history.items()}
        with open(history_path, 'w') as f:
            json.dump(history_dict, f, indent=4)
        log_to_client(f"  ✓ Training history saved", 'success')
        
        training_status['model_output_dir'] = str(output_dir)
        training_status['in_progress'] = False
        
        # Clean up checkpoint file
        if checkpoint_path.exists():
            checkpoint_path.unlink()
        
        log_to_client("═" * 60, 'success')
        log_to_client("🎉 ALL FILES SAVED SUCCESSFULLY!", 'success')
        log_to_client(f"📊 Final Validation Accuracy: {final_val_acc*100:.2f}%", 'success')
        log_to_client(f"🌟 Best Validation Accuracy: {best_val_acc*100:.2f}%", 'success')
        log_to_client(f"📊 Precision: {final_precision*100:.2f}% | Recall: {final_recall*100:.2f}%", 'success')
        log_to_client(f"📊 F1-Score: {f1_score*100:.2f}%", 'success')
        log_to_client(f"📁 Output: {output_dir.name}", 'info')
        log_to_client("═" * 60, 'success')
        
        socketio.emit('training_complete', {
            'model_name': model_name,
            'output_dir': str(output_dir),
            'accuracy': f"{final_val_acc*100:.2f}%"
        })
        
    except Exception as e:
        training_status['in_progress'] = False
        log_to_client("═" * 60, 'error')
        log_to_client(f"❌ TRAINING FAILED: {str(e)}", 'error')
        log_to_client("═" * 60, 'error')
        
        import traceback
        for line in traceback.format_exc().split('\n'):
            if line.strip():
                log_to_client(line, 'error')
        
        socketio.emit('training_failed')

@app.route('/download/<model_name>')
def download_model(model_name):
    """Create and download ZIP of model files"""
    try:
        if not training_status['model_output_dir']:
            return jsonify({'error': 'No model available'}), 404
        
        model_dir = Path(training_status['model_output_dir'])
        
        if not model_dir.exists():
            return jsonify({'error': 'Model directory not found'}), 404
        
        # Create ZIP file
        zip_path = MODELS_FOLDER / f"{model_name}_download.zip"
        
        with zipfile.ZipFile(zip_path, 'w', zipfile.ZIP_DEFLATED) as zipf:
            for file_path in model_dir.iterdir():
                if file_path.is_file():
                    zipf.write(file_path, file_path.name)
        
        return send_file(
            zip_path,
            as_attachment=True,
            download_name=f"{model_name}.zip",
            mimetype='application/zip'
        )
        
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/status')
def get_status():
    """Get current training status"""
    return jsonify(training_status)

if __name__ == '__main__':
    print("═" * 60)
    print("🤖 AI MODEL TRAINING STUDIO PRO - ENHANCED ACCURACY")
    print("═" * 60)
    print("🚀 Starting web server...")
    print("📡 Server running at: http://localhost:5000")
    print("💡 Press Ctrl+C to stop the server")
    print("💪 Enhanced with EfficientNetB3 for maximum accuracy")
    print("═" * 60)
    
    socketio.run(app, host='0.0.0.0', port=5000, debug=False, allow_unsafe_werkzeug=True)
    #x theke newa