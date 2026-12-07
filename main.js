document.addEventListener('DOMContentLoaded', () => {
  // State
  const uploads = {
    axial: null,
    coronal: null,
    sagittal: null
  };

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
    ['axial', 'coronal', 'sagittal'].forEach(plane => {
      uploads[plane] = null;
      document.getElementById(`preview-${plane}`).src = '';
      document.getElementById(`res-img-${plane}`).src = '';
    });
    previewContainer.classList.add('hidden');
    dropContent.classList.remove('hidden');
    input.value = '';
    checkReadyState();
  });

  async function handleFiles(files) {
    if (files.length !== 3) {
      alert("Please select exactly 3 MRI images (Axial, Coronal, Sagittal).");
      return;
    }

    const planes = ['axial', 'coronal', 'sagittal'];
    const readers = [];
    const readPromises = [];

    for (let i = 0; i < 3; i++) {
      if (!files[i].type.startsWith('image/')) {
        alert('All selected files must be images.');
        return;
      }
      const promise = new Promise((resolve) => {
        const reader = new FileReader();
        reader.onload = (e) => resolve(e.target.result);
        reader.readAsDataURL(files[i]);
      });
      readPromises.push(promise);
    }

    const results = await Promise.all(readPromises);

    // Validate distinctness
    if (results[0] === results[1] || results[1] === results[2] || results[0] === results[2]) {
      alert("Error: Duplicate images detected. Please provide 3 DISTINCT MRI scans.");
      return;
    }

    // Assign to states
    for (let i = 0; i < 3; i++) {
      const plane = planes[i];
      uploads[plane] = results[i];
      document.getElementById(`preview-${plane}`).src = results[i];
      document.getElementById(`res-img-${plane}`).src = results[i];
    }

    dropContent.classList.add('hidden');
    previewContainer.classList.remove('hidden');
    checkReadyState();
  }

  function checkReadyState() {
    const isReady = uploads.axial && uploads.coronal && uploads.sagittal;
    btnAnalyze.disabled = !isReady;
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
      
      if (progress === 20) scanText.innerText = "Extracting ROI via Attention U-Net...";
      if (progress === 40) scanText.innerText = "Generating Sobel Edge Maps...";
      if (progress === 60) scanText.innerText = "Processing Features in ConvNeXt V2...";
      if (progress === 80) scanText.innerText = "Applying Multi-Plane Attention Fusion...";
    }, 150);

    try {
      const formData = new FormData();
      formData.append("axial", dataURItoBlob(uploads.axial), "axial.jpg");
      formData.append("coronal", dataURItoBlob(uploads.coronal), "coronal.jpg");
      formData.append("sagittal", dataURItoBlob(uploads.sagittal), "sagittal.jpg");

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
    // Reset state
    ['axial', 'coronal', 'sagittal'].forEach(plane => {
      uploads[plane] = null;
      document.getElementById(`preview-${plane}`).src = '';
      document.getElementById(`res-img-${plane}`).src = '';
    });
    
    document.getElementById('preview-all-container').classList.add('hidden');
    document.getElementById('drop-all-content').classList.remove('hidden');
    document.getElementById('input-all').value = '';
    
    document.getElementById('scan-progress').style.width = '0%';
    document.getElementById('bar-coronal').style.width = '0%';
    document.getElementById('bar-axial').style.width = '0%';
    document.getElementById('bar-sagittal').style.width = '0%';
    
    checkReadyState();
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
