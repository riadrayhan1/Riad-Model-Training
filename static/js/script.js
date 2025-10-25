const socket = io();

let datasetPath = '';
let modelName = 'my_model';

// Update stats cards
function updateStats(data) {
    document.getElementById('dataset-size').textContent = `${data.total_images} images`;
    document.getElementById('classes-count').textContent = `${data.num_classes} labels`;
    document.getElementById('labels').value = data.labels.join(',');
}

// Handle dataset upload
document.getElementById('dataset-upload').addEventListener('change', async (event) => {
    const file = event.target.files[0];
    if (!file) return;

    const formData = new FormData();
    formData.append('dataset', file);

    try {
        const response = await fetch('/upload_dataset', {
            method: 'POST',
            body: formData
        });
        const data = await response.json();

        if (data.error) {
            alert(data.error);
            return;
        }

        datasetPath = data.dataset_path;
        document.getElementById('dataset-path').textContent = datasetPath;
        updateStats(data);
    } catch (error) {
        console.error('Upload error:', error);
        alert('Error uploading dataset');
    }
});

// Update slider values
document.getElementById('epochs').addEventListener('input', (e) => {
    document.getElementById('epochs-value').textContent = e.target.value;
});
document.getElementById('batch-size').addEventListener('input', (e) => {
    document.getElementById('batch-size-value').textContent = e.target.value;
});
document.getElementById('image-size').addEventListener('input', (e) => {
    document.getElementById('image-size-value').textContent = `${e.target.value}px`;
});
document.getElementById('learning-rate').addEventListener('input', (e) => {
    document.getElementById('learning-rate-value').textContent = parseFloat(e.target.value).toFixed(4);
});

// Start training
document.getElementById('train-button').addEventListener('click', async () => {
    if (!datasetPath) {
        alert('Please select a dataset folder!');
        return;
    }

    const labels = document.getElementById('labels').value;
    if (labels.split(',').filter(l => l.trim()).length < 2) {
        alert('Please enter at least 2 labels!');
        return;
    }

    document.getElementById('train-button').disabled = true;
    document.getElementById('download-button').disabled = true;
    document.getElementById('status').textContent = 'Training...';
    document.getElementById('status').className = 'card-text text-accent-orange';

    try {
        const response = await fetch('/start_training', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({
                dataset_path: datasetPath,
                model_name: document.getElementById('model-name').value,
                epochs: document.getElementById('epochs').value,
                batch_size: document.getElementById('batch-size').value,
                image_size: document.getElementById('image-size').value,
                learning_rate: document.getElementById('learning-rate').value,
                labels: document.getElementById('labels').value
            })
        });
        const data = await response.json();
        if (data.error) {
            alert(data.error);
            document.getElementById('train-button').disabled = false;
            document.getElementById('status').textContent = 'Ready';
            document.getElementById('status').className = 'card-text text-accent-green';
        }
    } catch (error) {
        console.error('Training error:', error);
        alert('Error starting training');
        document.getElementById('train-button').>(_button').disabled = false;
        document.getElementById('status').textContent = 'Ready';
        document.getElementById('status').className = 'card-text text-accent-green';
    }
});

// Download model
document.getElementById('download-button').addEventListener('click', () => {
    const modelName = document.getElementById('model-name').value;
    window.location.href = `/download/${modelName}`;
});

// WebSocket handlers
socket.on('log_message', (data) => {
    const consoleDiv = document.getElementById('console');
    const log = document.createElement('div');
    log.className = `text-${data.tag}`;
    log.textContent = data.message;
    consoleDiv.appendChild(log);
    consoleDiv.scrollTop = consoleDiv.scrollHeight;
});

socket.on('progress_update', (data) => {
    document.getElementById('overall progress').style.width = `${data.overall}%`;
    document.getElementById('progress-text').textContent = data.text;
});

socket.on('epoch_update', (data) => {
    document.getElementById('epoch-text').textContent = data.epoch_text;
    document.getElementById('time-text').textContent = data.time;
});

socket.on('accuracy_update', (data) => {
    document.getElementById('accuracy').textContent = data.accuracy;
});

socket.on('training_complete', (data) => {
    document.getElementById('epoch-progress').classList.remove('progress-bar-animated');
    document.getElementById('overall-progress').style.width = '100%';
    document.getElementById('progress-text').textContent = '100%';
    document.getElementById('train-button').disabled = false;
    document.getElementById('download-button').disabled = false;
    document.getElementById('status').textContent = 'Completed';
    document.getElementById('status').className = 'card-text text-success';
    alert(`Training Complete!\n\n✅ Model: ${data.model_name}.tflite\n✅ Labels: labels.txt\n✅ Info: model_info.json\n\n📁 Location: ${data.output_dir}\n\nClick 'Download Model' to save files.`);
});

socket.on('training_failed', () => {
    document.getElementById('epoch-progress').classList.remove('progress-bar-animated');
    document.getElementById('train-button').disabled = false;
    document.getElementById('status').textContent = 'Failed';
    document.getElementById('status').className = 'card-text text-error';
    alert('Training Failed! Please check the console for error details.');
});