document.addEventListener('DOMContentLoaded', () => {
  const video = document.getElementById('video');
  const canvas = document.getElementById('canvas');
  const ctx = canvas.getContext('2d');
  const startBtn = document.getElementById('startCam');
  const stopBtn = document.getElementById('stopCam');
  const intervalInput = document.getElementById('interval');
  const countDiv = document.getElementById('count');
  const statusDiv = document.getElementById('status');

  let stream = null;
  let timer = null;
  let busy = false;

  async function startCamera() {
    try {
      stream = await navigator.mediaDevices.getUserMedia({ video: true, audio: false });
      video.srcObject = stream;
      await video.play();
      canvas.width = video.videoWidth || 640;
      canvas.height = video.videoHeight || 480;
      startBtn.disabled = true;
      stopBtn.disabled = false;
      statusDiv.textContent = 'Статус: камера запущена';
      timer = setInterval(captureFrame, parseInt(intervalInput.value || 1000));
    } catch (e) {
      alert('Ошибка камеры: ' + e.message);
    }
  }

  function stopCamera() {
    if (timer) clearInterval(timer);
    if (stream) stream.getTracks().forEach(t => t.stop());
    stream = null;
    startBtn.disabled = false;
    stopBtn.disabled = true;
    statusDiv.textContent = 'Статус: остановлено';
  }

  async function captureFrame() {
    if (busy || !video || video.readyState < 2) return;
    busy = true;
    statusDiv.textContent = 'Статус: отправка кадра...';

    const off = document.createElement('canvas');
    off.width = video.videoWidth;
    off.height = video.videoHeight;
    off.getContext('2d').drawImage(video, 0, 0, off.width, off.height);

    off.toBlob(async blob => {
      try {
        const fd = new FormData();
        fd.append('image', blob, `cam_${Date.now()}.jpg`);
        const resp = await fetch('/infer', { method: 'POST', body: fd });
        const data = await resp.json();

        drawBoxes(off, data.boxes || []);
        countDiv.innerHTML = `Стульев: <strong>${data.detected_chairs ?? '-'}</strong>`;
        statusDiv.textContent = 'Статус: готово';
      } catch (e) {
        console.error('Inference error', e);
        statusDiv.textContent = 'Статус: ошибка';
      } finally {
        busy = false;
      }
    }, 'image/jpeg', 0.8);
  }

  function drawBoxes(imageCanvas, boxes) {
    canvas.width = imageCanvas.width;
    canvas.height = imageCanvas.height;
    ctx.clearRect(0, 0, canvas.width, canvas.height);
    ctx.drawImage(imageCanvas, 0, 0, canvas.width, canvas.height);
    ctx.lineWidth = 2;
    ctx.font = '16px Arial';

    // рисуем только стулья
    boxes.filter(b => b.class_name === 'chair').forEach(b => {
      const [x1, y1, x2, y2] = b.xyxy;
      ctx.strokeStyle = '#00ff66';
      ctx.fillStyle = ctx.strokeStyle;
      ctx.beginPath();
      ctx.rect(x1, y1, x2 - x1, y2 - y1);
      ctx.stroke();
      const label = `${b.class_name} ${Math.round(b.score*100)}%`;
      ctx.fillRect(x1, Math.max(0, y1 - 18), ctx.measureText(label).width + 6, 18);
      ctx.fillStyle = '#000';
      ctx.fillText(label, x1 + 3, Math.max(0, y1 - 3));
      ctx.fillStyle = '#fff';
    });
  }

  // события
  startBtn.addEventListener('click', startCamera);
  stopBtn.addEventListener('click', stopCamera);
  intervalInput.addEventListener('change', () => {
    if (timer) {
      clearInterval(timer);
      timer = setInterval(captureFrame, parseInt(intervalInput.value || 1000));
    }
  });
});
