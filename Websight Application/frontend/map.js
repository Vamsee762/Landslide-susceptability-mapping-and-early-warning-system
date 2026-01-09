const canvas = document.getElementById("map");
const ctx = canvas.getContext("2d");
const predictionResult = document.getElementById("prediction-result");
const clickInstruction = document.getElementById("click-instruction");
const latInput = document.getElementById("lat-input");
const lonInput = document.getElementById("lon-input");
const searchBtn = document.getElementById("search-btn");

let geojson = null;
let riskPoints = [];           // Random sampled points on load
let userQueryPoints = [];      // Points from user clicks/searches (with alert)
let currentMarker = null;      // Pulsing blue marker

// Resize canvas
function resizeCanvas() {
  canvas.width = window.innerWidth;
  canvas.height = window.innerHeight - 70;
}
resizeCanvas();
window.addEventListener("resize", resizeCanvas);

// Kodagu bounds
const bounds = { minLon: 75.20, maxLon: 76.35, minLat: 11.85, maxLat: 12.85 };

function project(lon, lat) {
  const x = (lon - bounds.minLon) / (bounds.maxLon - bounds.minLon) * canvas.width;
  const y = (bounds.maxLat - lat) / (bounds.maxLat - bounds.minLat) * canvas.height;
  return [x, y];
}

// Precise color mapping based on your backend alerts
function getColorFromAlert(alert) {
  if (alert.includes("RED") || alert.includes("HIGH SUSCEPTIBILITY")) 
    return "rgba(220, 53, 69, 0.75)";                    // Red
  if (alert.includes("ORANGE") || alert.includes("ELEVATED")) 
    return "rgba(253, 126, 20, 0.75)";                   // Orange
  if (alert.includes("YELLOW") || alert.includes("MODERATE")) 
    return "rgba(255, 193, 7, 0.75)";                    // Yellow
  if (alert.includes("SAFE") || alert.includes("LOW")) 
    return "rgba(40, 167, 69, 0.75)";                    // Green
  return "rgba(128, 128, 128, 0.5)";                    // Gray fallback
}

function getAlertClass(alert) {
  if (alert.includes("RED") || alert.includes("HIGH SUSCEPTIBILITY")) return "alert-red";
  if (alert.includes("ORANGE") || alert.includes("ELEVATED")) return "alert-orange";
  if (alert.includes("YELLOW") || alert.includes("MODERATE")) return "alert-yellow";
  if (alert.includes("SAFE") || alert.includes("LOW")) return "alert-safe";
  return "";
}

// Add pulsing marker
function addMarker(lat, lon) {
  if (currentMarker) currentMarker.remove();

  const [x, y] = project(lon, lat);
  const marker = document.createElement("div");
  marker.className = "pulse-marker";
  marker.style.left = `${x}px`;
  marker.style.top = `${y}px`;
  document.body.appendChild(marker);
  currentMarker = marker;
}

// Draw map, risk points, and user query points
function draw() {
  if (!geojson) return;
  ctx.clearRect(0, 0, canvas.width, canvas.height);

  // Draw Kodagu boundary
  ctx.fillStyle = "rgba(0, 123, 255, 0.08)";
  ctx.strokeStyle = "#007bff";
  ctx.lineWidth = 4;

  geojson.features.forEach(feature => {
    const coords = feature.geometry.coordinates;
    const rings = Array.isArray(coords[0][0][0]) ? coords : [coords];
    rings.forEach(ring => {
      ctx.beginPath();
      ring[0].forEach((coord, i) => {
        const [lon, lat] = coord;
        const [x, y] = project(lon, lat);
        i === 0 ? ctx.moveTo(x, y) : ctx.lineTo(x, y);
      });
      ctx.closePath();
    });
    ctx.fill();
    ctx.stroke();
  });

  // Draw all risk points (sampled + user queries)
  const allRiskPoints = [...riskPoints, ...userQueryPoints];

  allRiskPoints.forEach(p => {
    const [x, y] = project(p.lon, p.lat);
    ctx.beginPath();
    ctx.arc(x, y, 22, 0, Math.PI * 2);  // Slightly larger for visibility
    ctx.fillStyle = getColorFromAlert(p.alert);
    ctx.fill();
    // Optional: add subtle stroke for contrast
    ctx.strokeStyle = "rgba(0,0,0,0.2)";
    ctx.lineWidth = 2;
    ctx.stroke();
  });

  requestAnimationFrame(draw);
}

// Load GeoJSON and initial random risk points
fetch("https://cdn.jsdelivr.net/gh/udit-001/india-maps-data@8d907bc/geojson/states/karnataka.geojson")
  .then(res => res.json())
  .then(data => {
    const kodaguFeature = data.features.find(f =>
      ["kodagu", "coorg"].includes((f.properties?.district || f.properties?.dtname || "").toLowerCase())
    );

    if (!kodaguFeature) { alert("Kodagu boundary not found"); return; }

    geojson = { type: "FeatureCollection", features: [kodaguFeature] };

    const bbox = turf.bbox(geojson);
    const candidates = turf.randomPoint(120, { bbox }).features;
    const inside = candidates.filter(p => turf.booleanPointInPolygon(p, kodaguFeature)).slice(0, 60);

    Promise.all(inside.map(p => {
      const [lon, lat] = p.geometry.coordinates;
      return fetch(`http://localhost:8000/predict?lat=${lat}&lon=${lon}`)
        .then(r => r.json())
        .then(data => ({ lat, lon, alert: data.alert }))
        .catch(() => null);
    }))
    .then(results => {
      riskPoints = results.filter(r => r !== null);
      draw(); // Start rendering
    });
  });

// Helpers
function getLatLonFromClick(x, y) {
  const lon = bounds.minLon + (x / canvas.width) * (bounds.maxLon - bounds.minLon);
  const lat = bounds.maxLat - (y / canvas.height) * (bounds.maxLat - bounds.minLat);
  return { lat, lon };
}

function isInsideKodagu(lat, lon) {
  if (!geojson) return false;
  return turf.booleanPointInPolygon(turf.point([lon, lat]), geojson.features[0]);
}

// Main function: fetch prediction and update map + UI
async function showPrediction(lat, lon) {
  if (!isInsideKodagu(lat, lon)) {
    alert("This location is outside Kodagu district.");
    return;
  }

  clickInstruction.textContent = "Fetching prediction...";

  try {
    const res = await fetch(`http://localhost:8000/predict?lat=${lat}&lon=${lon}`);
    if (!res.ok) throw new Error("Server error");
    const data = await res.json();

    const alertClass = getAlertClass(data.alert);

    predictionResult.innerHTML = `
      <strong>Latitude:</strong> ${lat.toFixed(4)}<br>
      <strong>Longitude:</strong> ${lon.toFixed(4)}<br><br>
      <strong>Alert Level:</strong> <span class="${alertClass}">${data.alert}</span><br>
      <strong>Susceptibility Score:</strong> ${data.susceptibility}<br><br>
      <strong>Rainfall (mm):</strong><br>
      • 1-day: ${data.rainfall["1d"]} mm<br>
      • 3-day cumulative: ${data.rainfall["3d"]} mm<br>
      • 7-day cumulative: ${data.rainfall["7d"]} mm<br><br>
      <strong>Time Window:</strong> ${data.time_window}
    `;

    clickInstruction.textContent = "👆 Click or search another location";

    // Add pulsing marker
    addMarker(lat, lon);

    // Add colored risk circle to user queries (persists on map)
    userQueryPoints.push({ lat, lon, alert: data.alert });

  } catch (err) {
    console.error(err);
    predictionResult.innerHTML = "<span style='color:red;'>Backend service unavailable.</span>";
  }
}

// Event Listeners
canvas.addEventListener("click", e => {
  const rect = canvas.getBoundingClientRect();
  const x = e.clientX - rect.left;
  const y = e.clientY - rect.top;
  const { lat, lon } = getLatLonFromClick(x, y);
  showPrediction(lat, lon);
});

searchBtn.addEventListener("click", () => {
  const lat = parseFloat(latInput.value);
  const lon = parseFloat(lonInput.value);
  if (isNaN(lat) || isNaN(lon)) {
    alert("Please enter valid coordinates.");
    return;
  }
  showPrediction(lat, lon);

  // Clear inputs
  latInput.value = "";
  lonInput.value = "";
});