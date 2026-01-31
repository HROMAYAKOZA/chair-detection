document.addEventListener('DOMContentLoaded', () => {
  const inferBtn = document.getElementById('inferBtn');
  const imageInput = document.getElementById('imageInput');
  const statsDiv = document.getElementById('stats');
  const canvas = document.getElementById('canvas');
  const ctx = canvas.getContext('2d');
  const loadingDiv = document.getElementById('loading');
  const refreshBtn = document.getElementById('refreshHistory');
  const historyList = document.getElementById('historyList');
  const clearBtn = document.getElementById('clearHistoryBtn');
  const parseDirBtn = document.getElementById('parseDirBtn');
  const exportBtn = document.getElementById('exportBtn');
  const toggleBtn = document.getElementById('toggleHistoryBtn');
  let historyCollapsed = true;
  const HISTORY_VISIBLE = 6;

  async function fetchHistory() {
    try {
      const resp = await fetch('/history');
      const data = await resp.json();
      historyList.innerHTML = '';
      data.forEach(row => {
        const li = document.createElement('li');
        const date = new Date(row.ts).toLocaleString();
        const visLink = row.vis_path ? `<a href="/vis/${row.vis_path.split('/').pop()}" target="_blank">Просмотр</a>` : '';
        const timeStr = row.processing_time ? (Number(row.processing_time).toFixed(2) + 's') : '—';
        li.innerHTML = `${date} — ${row.filename} — Стульев: ${row.detected_chairs} — Время: ${timeStr} ${visLink}`;
        historyList.appendChild(li);
      });
      // apply collapse state
      updateHistoryVisibility();
    } catch(e){
      console.error('History fetch error', e);
    }
  }

  function updateHistoryVisibility() {
    const items = Array.from(historyList.children);
    if (!toggleBtn) return;
    if (items.length <= HISTORY_VISIBLE) {
      toggleBtn.style.display = 'none';
      items.forEach(i => i.style.display = 'flex');
      return;
    }
    toggleBtn.style.display = 'inline-block';
    if (historyCollapsed) {
      items.forEach((li, idx) => { li.style.display = idx < HISTORY_VISIBLE ? 'flex' : 'none'; });
      toggleBtn.textContent = 'Показать ещё';
    } else {
      items.forEach(i => i.style.display = 'flex');
      toggleBtn.textContent = 'Скрыть';
    }
  }

  function drawBoxes(image, boxes) {
    canvas.width = image.width;
    canvas.height = image.height;
    ctx.clearRect(0, 0, canvas.width, canvas.height);
    ctx.drawImage(image, 0, 0, canvas.width, canvas.height);
    ctx.lineWidth = 2;
    ctx.font = '16px Arial';

    // фильтруем только стулья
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

  async function runInference() {
    if (!imageInput.files.length) return;
    const file = imageInput.files[0];
    const fd = new FormData();
    fd.append('image', file);
    loadingDiv.style.display = 'block';
    statsDiv.innerHTML = '';
    ctx.clearRect(0, 0, canvas.width, canvas.height);

    try {
      const resp = await fetch('/infer', { method: 'POST', body: fd });
      const data = await resp.json();

      const pt = data.processing_time ? Number(data.processing_time).toFixed(2) + 's' : '—';
      statsDiv.innerHTML = `<strong>Стульев найдено:</strong> ${data.detected_chairs} — Время: ${pt}`;

      const img = new Image();
      img.onload = () => drawBoxes(img, data.boxes || []);
      img.src = URL.createObjectURL(file);

      fetchHistory();
    } catch(e) {
      console.error('Inference error', e);
      alert('Ошибка при инференсе');
    } finally {
      loadingDiv.style.display = 'none';
    }
  }

  inferBtn.addEventListener('click', runInference);
  imageInput.addEventListener('change', runInference);

  refreshBtn.addEventListener('click', fetchHistory);
  if (clearBtn) {
    clearBtn.addEventListener('click', async () => {
      if (!confirm('Очистить историю и удалить все файлы в папке results?')) return;
      try {
        const resp = await fetch('/clear_history', { method: 'POST' });
        const data = await resp.json();
        if (data && data.status === 'ok') {
          alert('История очищена');
          fetchHistory();
        } else {
          alert('Ошибка при очистке: ' + (data.error || JSON.stringify(data)));
        }
      } catch (e) {
        console.error('Clear history error', e);
        alert('Ошибка при попытке очистить историю');
      }
    });
  }
  if (parseDirBtn) {
    parseDirBtn.addEventListener('click', async () => {
      if (!confirm('Запустить парсинг папки "chair_images"?')) return;
      const limitStr = prompt('Максимум файлов для обработки (число):', '200');
      const limit = parseInt(limitStr || '200', 10) || 200;
      loadingDiv.style.display = 'block';
      try {
        const resp = await fetch('/infer_dir', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ dir: 'chair_images', limit })
        });
        const data = await resp.json();
        if (resp.ok) {
          alert(`Готово. Обработано: ${data.processed || data.results?.length || 0}`);
          fetchHistory();
        } else {
          alert('Ошибка при парсинге: ' + (data.error || JSON.stringify(data)));
        }
      } catch (e) {
        console.error('infer_dir error', e);
        alert('Ошибка при выполнении запроса');
      } finally {
        loadingDiv.style.display = 'none';
      }
    });
  }
  if (exportBtn) {
    exportBtn.addEventListener('click', () => {
      // Trigger browser download
      window.location.href = '/export';
    });
  }
  if (toggleBtn) {
    toggleBtn.addEventListener('click', () => {
      historyCollapsed = !historyCollapsed;
      updateHistoryVisibility();
    });
  }
  fetchHistory();
});
