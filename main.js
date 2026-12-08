document.addEventListener('DOMContentLoaded', () => {
  const PLANES = ['axial', 'coronal', 'sagittal'];

  // The three picked scans, in the order they were chosen: { dataUrl, plane }
  let scans = [];

  // Elements
  const sections = {
    upload: document.getElementById('upload-section'),
    scanning: document.getElementById('scanning-section'),
    results: document.getElementById('results-section'),
    methodology: document.getElementById('methodology-section')
  };

  const btnViewMethodology = document.getElementById('view-methodology');
  const btnBackFromMethodology = document.getElementById('back-from-methodology');

  const btnAnalyze = document.getElementById('analyze-btn');
  const btnReset = document.getElementById('reset-btn');

  // Initialize Drop Zone
  const dropZone = document.getElementById('drop-all');
  const input = document.getElementById('input-all');
  const previewContainer = document.getElementById('preview-all-container');
  const dropContent = document.getElementById('drop-all-content');
  const removeBtn = document.getElementById('remove-all-btn');

  // Click to open file dialog
  dropZone.addEventListener('click', (e) => {
    if (e.target.id !== 'remove-all-btn') {
      input.click();
    }
  });

  // Handle file selection
  input.addEventListener('change', (e) => {
    handleFiles(e.target.files);
  });

  // Drag and Drop
  dropZone.addEventListener('dragover', (e) => {
    e.preventDefault();
    dropZone.classList.add('dragover');
  });

  dropZone.addEventListener('dragleave', () => {
    dropZone.classList.remove('dragover');
  });

  dropZone.addEventListener('drop', (e) => {
    e.preventDefault();
    dropZone.classList.remove('dragover');
    handleFiles(e.dataTransfer.files);
  });

  // Remove files
  removeBtn.addEventListener('click', (e) => {
    e.stopPropagation();
    clearScans();
  });

  // Keep clicks on the plane menus from opening the file dialog
  for (let i = 0; i < 3; i++) {
    const select = document.getElementById(`plane-${i}`);
    select.addEventListener('click', (e) => e.stopPropagation());
    select.addEventListener('change', () => setPlane(i, select.value));
  }

  function clearScans() {
    scans = [];
    for (let i = 0; i < 3; i++) document.getElementById(`preview-${i}`).src = '';
    PLANES.forEach(plane => { document.getElementById(`res-img-${plane}`).src = ''; });
    previewContainer.classList.add('hidden');
    dropContent.classList.remove('hidden');
    input.value = '';
    checkReadyState();
  }

  // Guess the plane from the file name ("..._cor_...", "sagittal.png"), else use pick order
  function guessPlanes(names) {
    const hints = { axial: /ax/i, coronal: /cor/i, sagittal: /sag/i };
    const planes = names.map(name => PLANES.find(p => hints[p].test(name)) || null);
    const unused = PLANES.filter(p => !planes.includes(p));
    const seen = new Set();
    return planes.map(p => {
      if (p && !seen.has(p)) { seen.add(p); return p; }
      return unused.shift();
    });
  }

  // Give scan i the chosen plane; whichever scan had it takes scan i's old plane
  function setPlane(i, plane) {
    const other = scans.findIndex((s, j) => j !== i && s.plane === plane);
    if (other !== -1) scans[other].plane = scans[i].plane;
    scans[i].plane = plane;
    scans.forEach((s, j) => { document.getElementById(`plane-${j}`).value = s.plane; });
  }

  async function handleFiles(files) {
    files = Array.from(files);
    if (files.length !== 3) {
      alert("Please select exactly 3 MRI images: one axial, one coronal and one sagittal.");
      return;
    }
    if (!files.every(f => f.type.startsWith('image/'))) {
      alert('All selected files must be images.');
      return;
    }

    const dataUrls = await Promise.all(files.map(file => new Promise((resolve) => {
      const reader = new FileReader();
      reader.onload = (e) => resolve(e.target.result);
      reader.readAsDataURL(file);
    })));

    if (new Set(dataUrls).size !== 3) {
      alert("Two of these images are the same. Please pick 3 different scans.");
      return;
    }

    const planes = guessPlanes(files.map(f => f.name));
    scans = dataUrls.map((dataUrl, i) => ({ dataUrl, plane: planes[i] }));
    scans.forEach((scan, i) => {
      document.getElementById(`preview-${i}`).src = scan.dataUrl;
      document.getElementById(`plane-${i}`).value = scan.plane;
    });

    dropContent.classList.add('hidden');
    previewContainer.classList.remove('hidden');
    checkReadyState();
  }

  function checkReadyState() {
    btnAnalyze.disabled = scans.length !== 3;
  }

  function switchSection(sectionId) {
    Object.values(sections).forEach(sec => sec.classList.remove('active'));
    sections[sectionId].classList.add('active');
  }

  // Helper to convert base64 data URL to Blob for FormData
  function dataURItoBlob(dataURI) {
    const byteString = atob(dataURI.split(',')[1]);
    const mimeString = dataURI.split(',')[0].split(':')[1].split(';')[0];
    const ab = new ArrayBuffer(byteString.length);
    const ia = new Uint8Array(ab);
    for (let i = 0; i < byteString.length; i++) {
        ia[i] = byteString.charCodeAt(i);
    }
    return new Blob([ab], {type: mimeString});
  }

  // Analysis Flow
  btnAnalyze.addEventListener('click', async () => {
    switchSection('scanning');
    
    const progressBar = document.getElementById('scan-progress');
    const scanText = document.getElementById('scan-text');
    let progress = 0;
    
    // Simulate UI progress while fetching
    const interval = setInterval(() => {
      progress += 5;
      if (progress > 90) progress = 90; // Hold at 90% until fetch completes
      progressBar.style.width = `${progress}%`;
      
      if (progress === 20) scanText.innerText = "Cropping the brain region...";
      if (progress === 40) scanText.innerText = "Making Sobel edge maps...";
      if (progress === 60) scanText.innerText = "Running the ConvNeXt V2 encoder...";
      if (progress === 80) scanText.innerText = "Weighing the three planes...";
    }, 150);

    try {
      const formData = new FormData();
      scans.forEach(scan => {
        formData.append(scan.plane, dataURItoBlob(scan.dataUrl), `${scan.plane}.png`);
      });

      // Call the Python FastAPI backend (same server in production; the Vite
      // dev server proxies /api to port 8000 while developing).
      const response = await fetch("/api/predict", {
        method: "POST",
        body: formData
      });

      if (!response.ok) {
        const errorData = await response.json().catch(() => ({}));
        const detail = errorData.detail || response.statusText;
        const err = new Error(detail);
        err.responseMsg = `Analysis Error: ${detail}`;
        throw err;
      }

      const data = await response.json();
      
      clearInterval(interval);
      progressBar.style.width = "100%";
      scanText.innerText = "Analysis Complete!";
      
      setTimeout(() => showResults(data), 500);

    } catch (error) {
      clearInterval(interval);
      console.error(error);
      
      let errorMsg = "Could not reach the model server. Please try again in a moment.";
      if (error.responseMsg) {
        errorMsg = error.responseMsg;
      } else {
        errorMsg += "\n\nDetails: " + error.message;
      }
      
      alert(errorMsg);
      switchSection('upload');
    }
  });

  function showResults(data) {
    switchSection('results');
    
    const gaWeeks = data.ga_weeks.toFixed(2);
    const coronalW = data.weights.coronal;
    const axialW = data.weights.axial;
    const sagittalW = data.weights.sagittal;

    PLANES.forEach(plane => {
      document.getElementById(`res-img-${plane}`).src = data.inputs?.[plane] || '';
    });

    // Animate numbers and bars
    document.getElementById('res-age').innerText = gaWeeks;
    
    document.getElementById('res-w-coronal').innerText = `${coronalW}%`;
    document.getElementById('res-w-axial').innerText = `${axialW}%`;
    document.getElementById('res-w-sagittal').innerText = `${sagittalW}%`;

    setTimeout(() => {
      document.getElementById('bar-coronal').style.width = `${coronalW}%`;
      document.getElementById('bar-axial').style.width = `${axialW}%`;
      document.getElementById('bar-sagittal').style.width = `${sagittalW}%`;
    }, 100);
  }

  // Reset Flow
  btnReset.addEventListener('click', () => {
    clearScans();

    document.getElementById('scan-progress').style.width = '0%';
    document.getElementById('bar-coronal').style.width = '0%';
    document.getElementById('bar-axial').style.width = '0%';
    document.getElementById('bar-sagittal').style.width = '0%';
    switchSection('upload');
  });

  // Methodology Toggle
  btnViewMethodology.addEventListener('click', () => {
    switchSection('methodology');
  });

  btnBackFromMethodology.addEventListener('click', () => {
    switchSection('upload');
  });
});
