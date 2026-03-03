import { useState } from 'react';
import './App.css';

function App() {
  const [selectedFile, setSelectedFile] = useState(null);
  const [preview, setPreview] = useState(null);
  const [resultImage, setResultImage] = useState(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState(null);
  const [dragActive, setDragActive] = useState(false);

  const handleFileSelect = (file) => {
    if (file && (file.type === 'image/jpeg' || file.type === 'image/png')) {
      setSelectedFile(file);
      setPreview(URL.createObjectURL(file));
      setResultImage(null);
      setError(null);
    } else {
      setError('Please select a valid JPG or PNG image.');
    }
  };

  const handleInputChange = (e) => {
    handleFileSelect(e.target.files[0]);
  };

  const handleDrag = (e) => {
    e.preventDefault();
    e.stopPropagation();
    if (e.type === 'dragenter' || e.type === 'dragover') setDragActive(true);
    else if (e.type === 'dragleave') setDragActive(false);
  };

  const handleDrop = (e) => {
    e.preventDefault();
    e.stopPropagation();
    setDragActive(false);
    if (e.dataTransfer.files && e.dataTransfer.files[0]) {
      handleFileSelect(e.dataTransfer.files[0]);
    }
  };

  const handleScan = async () => {
    if (!selectedFile) return;

    setLoading(true);
    setError(null);
    setResultImage(null);

    try {
      const formData = new FormData();
      formData.append('file', selectedFile);

      const res = await fetch('http://localhost:8000/scan-image/', {
        method: 'POST',
        body: formData,
      });

      if (!res.ok) {
        const err = await res.json();
        throw new Error(err.detail || 'Scan failed.');
      }

      const data = await res.json();
      if (data.status === 'no_faces') {
        setError('No faces were detected in the uploaded image.');
      } else {
        setResultImage(`data:image/jpeg;base64,${data.image_base64}`);
      }
    } catch (err) {
      setError(err.message || 'Network error. Is the backend running?');
    } finally {
      setLoading(false);
    }
  };

  const handleReset = () => {
    setSelectedFile(null);
    setPreview(null);
    setResultImage(null);
    setError(null);
  };

  return (
    <div className="app">
      {/* Animated background particles */}
      <div className="bg-grid" />
      <div className="bg-glow bg-glow--1" />
      <div className="bg-glow bg-glow--2" />

      <header className="header">
        <div className="header__icon">⬡</div>
        <h1 className="header__title">Imperial Face Scanner</h1>
        <p className="header__sub">AI-Powered Facial Recognition Engine</p>
      </header>

      <main className="main">
        {/* Upload Zone */}
        <section className="card upload-card">
          <h2 className="card__title">
            <span className="card__dot" />
            Upload Target Image
          </h2>

          <div
            className={`dropzone ${dragActive ? 'dropzone--active' : ''} ${preview ? 'dropzone--has-file' : ''}`}
            onDragEnter={handleDrag}
            onDragLeave={handleDrag}
            onDragOver={handleDrag}
            onDrop={handleDrop}
            onClick={() => document.getElementById('file-input').click()}
          >
            <input
              id="file-input"
              type="file"
              accept=".jpg,.jpeg,.png"
              onChange={handleInputChange}
              hidden
            />
            {preview ? (
              <img src={preview} alt="Preview" className="dropzone__preview" />
            ) : (
              <div className="dropzone__placeholder">
                <span className="dropzone__icon">⇪</span>
                <span className="dropzone__text">
                  Drop an image here or <strong>click to browse</strong>
                </span>
                <span className="dropzone__hint">JPG or PNG • Max 10 MB</span>
              </div>
            )}
          </div>

          {selectedFile && (
            <div className="upload-meta">
              <span className="upload-meta__name">{selectedFile.name}</span>
              <span className="upload-meta__size">
                {(selectedFile.size / 1024).toFixed(1)} KB
              </span>
            </div>
          )}

          <div className="actions">
            <button
              className="btn btn--primary"
              onClick={handleScan}
              disabled={!selectedFile || loading}
            >
              {loading ? (
                <span className="btn__loading">
                  <span className="spinner" />
                  Scanning…
                </span>
              ) : (
                '⬡ Scan Database'
              )}
            </button>
            {(preview || resultImage) && (
              <button className="btn btn--ghost" onClick={handleReset}>
                Reset
              </button>
            )}
          </div>

          {error && <p className="error-msg">⚠ {error}</p>}
        </section>

        {/* Result Zone */}
        {resultImage && (
          <section className="card result-card">
            <h2 className="card__title">
              <span className="card__dot card__dot--green" />
              Scan Complete
            </h2>
            <div className="result-image-wrap">
              <img src={resultImage} alt="Scan result" className="result-image" />
            </div>
            <a
              href={resultImage}
              download="scan_result.jpg"
              className="btn btn--secondary"
            >
              ↓ Download Result
            </a>
          </section>
        )}
      </main>

      <footer className="footer">
        <span>Imperial Face Scanner</span>
        <span className="footer__sep">·</span>
        <span>HOG Model • i3 Optimised</span>
      </footer>
    </div>
  );
}

export default App;
