import {MnistData} from './data.js';

const statusText = document.getElementById('status');
const predictBtn = document.getElementById('predict-btn');
const clearBtn = document.getElementById('clear-btn');
const resultDiv = document.getElementById('result-number');
const resultText = document.getElementById('result-text');
const canvas = document.getElementById('canvas');
const ctx = canvas.getContext('2d', { willReadFrequently: true });

// Initialize Canvas
ctx.fillStyle = "black";
ctx.fillRect(0, 0, canvas.width, canvas.height);

let isDrawing = false;
let lastX = 0;
let lastY = 0;

function drawStart(e) {
    isDrawing = true;
    const rect = canvas.getBoundingClientRect();
    const clientX = e.touches ? e.touches[0].clientX : e.clientX;
    const clientY = e.touches ? e.touches[0].clientY : e.clientY;
    lastX = clientX - rect.left;
    lastY = clientY - rect.top;
}

function drawMove(e) {
    if (!isDrawing) return;
    e.preventDefault();
    const rect = canvas.getBoundingClientRect();
    const clientX = e.touches ? e.touches[0].clientX : e.clientX;
    const clientY = e.touches ? e.touches[0].clientY : e.clientY;
    const currentX = clientX - rect.left;
    const currentY = clientY - rect.top;

    ctx.beginPath();
    ctx.moveTo(lastX, lastY);
    ctx.lineTo(currentX, currentY);
    ctx.strokeStyle = "white";
    ctx.lineWidth = 22; // Increased line width to match MNIST dataset properties
    ctx.lineCap = "round";
    ctx.lineJoin = "round";
    ctx.stroke();

    lastX = currentX;
    lastY = currentY;
}

function drawEnd() {
    isDrawing = false;
}

canvas.addEventListener('mousedown', drawStart);
canvas.addEventListener('mousemove', drawMove);
canvas.addEventListener('mouseup', drawEnd);
canvas.addEventListener('mouseout', drawEnd);

canvas.addEventListener('touchstart', drawStart, {passive: false});
canvas.addEventListener('touchmove', drawMove, {passive: false});
canvas.addEventListener('touchend', drawEnd);

clearBtn.addEventListener('click', () => {
    ctx.fillStyle = "black";
    ctx.fillRect(0, 0, canvas.width, canvas.height);
    resultDiv.innerText = "?";
    resultText.innerText = "숫자를 그려보세요";
});

let model;

async function init() {
    try {
        statusText.innerText = '데이터 다운로드 중... (초기 1회)';
        const data = new MnistData();
        await data.load();

        statusText.innerText = 'AI 모델 생성 및 집중 학습 중 (약 10~15초 소요)...';
        model = tf.sequential();
        model.add(tf.layers.conv2d({inputShape: [28, 28, 1], kernelSize: 5, filters: 16, activation: 'relu'}));
        model.add(tf.layers.maxPooling2d({poolSize: [2, 2], strides: [2, 2]}));
        model.add(tf.layers.conv2d({kernelSize: 5, filters: 32, activation: 'relu'}));
        model.add(tf.layers.maxPooling2d({poolSize: [2, 2], strides: [2, 2]}));
        model.add(tf.layers.flatten());
        model.add(tf.layers.dense({units: 64, activation: 'relu'}));
        model.add(tf.layers.dense({units: 10, activation: 'softmax'}));

        model.compile({optimizer: 'adam', loss: 'categoricalCrossentropy', metrics: ['accuracy']});

        // Use entire training dataset for maximum accuracy
        const TRAIN_DATA_SIZE = 55000;
        const BATCH_SIZE = 512;
        
        const [trainXs, trainYs] = tf.tidy(() => {
            const d = data.nextTrainBatch(TRAIN_DATA_SIZE);
            return [
                d.xs.reshape([TRAIN_DATA_SIZE, 28, 28, 1]),
                d.labels
            ];
        });

        await model.fit(trainXs, trainYs, {
            batchSize: BATCH_SIZE,
            epochs: 5,
            shuffle: true
        });

        tf.dispose([trainXs, trainYs]);

        statusText.innerText = '준비 완료! 캔버스에 숫자를 그려보세요.';
        statusText.style.color = '#48C98A';
        predictBtn.disabled = false;
        clearBtn.disabled = false;
    } catch (e) {
        console.error(e);
        statusText.innerText = '오류 발생: ' + e.message;
        statusText.style.color = '#FF6B88';
    }
}

function preprocessCanvas(sourceCanvas) {
    // 1. Get raw pixels
    const imgData = ctx.getImageData(0, 0, sourceCanvas.width, sourceCanvas.height);
    const data = imgData.data;

    // 2. Find bounding box
    let minX = sourceCanvas.width, minY = sourceCanvas.height, maxX = -1, maxY = -1;
    for (let y = 0; y < sourceCanvas.height; y++) {
        for (let x = 0; x < sourceCanvas.width; x++) {
            const i = (y * sourceCanvas.width + x) * 4;
            if (data[i] > 0 || data[i+1] > 0 || data[i+2] > 0) { // Not pure black
                if (x < minX) minX = x;
                if (x > maxX) maxX = x;
                if (y < minY) minY = y;
                if (y > maxY) maxY = y;
            }
        }
    }

    if (maxX === -1) { // Empty canvas
        return tf.zeros([1, 28, 28, 1]);
    }

    const boxWidth = maxX - minX + 1;
    const boxHeight = maxY - minY + 1;

    // 3. Scale the cropped image to fit inside a 20x20 box (MNIST standard)
    const scale = 20.0 / Math.max(boxWidth, boxHeight);
    const scaledWidth = Math.max(1, Math.round(boxWidth * scale));
    const scaledHeight = Math.max(1, Math.round(boxHeight * scale));

    const tempCanvas = document.createElement('canvas');
    tempCanvas.width = 28;
    tempCanvas.height = 28;
    const tempCtx = tempCanvas.getContext('2d');
    
    // Fill with black
    tempCtx.fillStyle = 'black';
    tempCtx.fillRect(0, 0, 28, 28);

    // Draw scaled cropped region centered roughly
    const dx = Math.round((28 - scaledWidth) / 2);
    const dy = Math.round((28 - scaledHeight) / 2);

    tempCtx.drawImage(
        sourceCanvas, 
        minX, minY, boxWidth, boxHeight,
        dx, dy, scaledWidth, scaledHeight
    );

    // 4. Calculate Center of Mass (CoM)
    const scaledData = tempCtx.getImageData(0, 0, 28, 28).data;
    let sumX = 0, sumY = 0, totalMass = 0;
    
    for (let y = 0; y < 28; y++) {
        for (let x = 0; x < 28; x++) {
            const i = (y * 28 + x) * 4;
            const mass = scaledData[i]; // Use Red channel as mass
            if (mass > 0) {
                sumX += x * mass;
                sumY += y * mass;
                totalMass += mass;
            }
        }
    }

    let shiftX = 0, shiftY = 0;
    if (totalMass > 0) {
        const cx = sumX / totalMass;
        const cy = sumY / totalMass;
        // Translate CoM to (14, 14) which is the true center
        shiftX = Math.round(14 - cx);
        shiftY = Math.round(14 - cy);
    }

    // 5. Shift the image to the exact Center of Mass
    const finalCanvas = document.createElement('canvas');
    finalCanvas.width = 28;
    finalCanvas.height = 28;
    const finalCtx = finalCanvas.getContext('2d');
    
    finalCtx.fillStyle = 'black';
    finalCtx.fillRect(0, 0, 28, 28);
    finalCtx.drawImage(tempCanvas, shiftX, shiftY);

    // 6. Convert to tensor
    return tf.browser.fromPixels(finalCanvas)
        .mean(2) // Grayscale
        .expandDims(2)
        .expandDims(0)
        .toFloat()
        .div(255.0);
}

predictBtn.addEventListener('click', async () => {
    if (!model) return;
    
    predictBtn.disabled = true;
    predictBtn.innerText = '인식 중...';

    // small timeout to let UI update
    setTimeout(async () => {
        const tensor = preprocessCanvas(canvas);
        const predictions = await model.predict(tensor).data();
        
        let highestIndex = 0;
        let highestProb = 0;
        for (let i = 0; i < predictions.length; i++) {
            if (predictions[i] > highestProb) {
                highestProb = predictions[i];
                highestIndex = i;
            }
        }

        resultDiv.innerText = highestIndex;
        resultText.innerText = `확률: ${(highestProb * 100).toFixed(2)}%`;
        
        tensor.dispose();
        predictBtn.disabled = false;
        predictBtn.innerText = '인식하기';
    }, 50);
});

// Start initialization
init();
