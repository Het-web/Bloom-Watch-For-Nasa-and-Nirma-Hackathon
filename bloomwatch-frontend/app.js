// BloomWatch Frontend - Using Real ML Model Results
// Based on Gradient Boosting Model with RÂ² = 0.919

// Time steps from your actual model training
const timeSteps = ["2024-10-06", "2024-10-13", "2024-10-20", "2024-10-27", "2024-11-03", "2024-11-10", "2024-11-17", "2024-11-24", "2024-12-01", "2024-12-08", "2024-12-15", "2024-12-22"];

// Enhanced color scheme based on your bloom intensity patterns
function getColor(intensity) {
    // More nuanced color scale matching your data patterns
    if (intensity >= 0.9) return '#8B0000';      // Dark Red - Peak bloom (Nov-Dec)
    if (intensity >= 0.7) return '#DC143C';      // Crimson - Very High bloom 
    if (intensity >= 0.5) return '#FF6347';      // Tomato - High bloom
    if (intensity >= 0.3) return '#FFA500';      // Orange - Medium bloom
    if (intensity >= 0.1) return '#FFD700';      // Gold - Low bloom
    return '#9ACD32';                            // Yellow-green - Minimal bloom
}

// Dynamic marker size based on intensity (larger range)
function getRadius(intensity) {
    return 6 + Math.round(intensity * 18);  // 6px to 24px range
}

// Global variables
let map, markerLayer, geojsonData, currentDateIndex = 0;

function initMap() {
    // Initialize map with better view of California
    map = L.map('map').setView([36.5, -119.5], 6);
    
    // Use satellite tiles for better agricultural context
    L.tileLayer('https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}', {
        maxZoom: 19,
        attribution: 'Esri, Maxar, GeoEye | BloomWatch ML Predictions (RÂ²=0.92)'
    }).addTo(map);
    
    // Add OpenStreetMap as alternative
    const osmLayer = L.tileLayer('https://{s}.tile.openstreetmap.org/{z}/{x}/{y}.png', {
        maxZoom: 19,
        attribution: 'Â© OpenStreetMap contributors'
    });
    
    // Layer control
    const baseLayers = {
        "Satellite": map._layers[Object.keys(map._layers)[0]],
        "Street Map": osmLayer
    };
    L.control.layers(baseLayers).addTo(map);
    
    // Create marker layer
    markerLayer = L.layerGroup().addTo(map);
    
    // Load California boundary
    loadCaliforniaBoundary();
    
    // Load predictions and initialize
    loadPredictions();
}

function loadCaliforniaBoundary() {
    // Load your California GeoJSON boundary
    fetch('cali.json')
        .then(response => response.json())
        .then(data => {
            L.geoJSON(data, {
                style: {
                    fillColor: 'transparent',
                    weight: 2,
                    opacity: 1,
                    color: '#2E8B57',
                    dashArray: '5, 5',
                    fillOpacity: 0.1
                }
            }).addTo(map);
        })
        .catch(error => console.log('California boundary not loaded:', error));
}

function loadPredictions() {
    fetch('bloom_predictions.geojson')
        .then(response => response.json())
        .then(data => {
            geojsonData = data;
            console.log(`Loaded ${data.features.length} prediction locations`);
            console.log(`Model accuracy: ${data.metadata.model_accuracy * 100}%`);
            
            // Initialize with first time step
            updateMap(timeSteps[0]);
            setupControls();
            updateInfoPanel(timeSteps[0]);
            
            // Start auto-animation (optional)
            // startAnimation();
        })
        .catch(error => {
            console.error('Error loading predictions:', error);
            alert('Could not load bloom predictions. Please check if files exist.');
        });
}

function updateMap(selectedDate) {
    // Clear existing markers
    markerLayer.clearLayers();
    
    if (!geojsonData || !geojsonData.features) return;
    
    // Add markers for each location
    geojsonData.features.forEach(feature => {
        const coords = feature.geometry.coordinates;
        const props = feature.properties;
        const prediction = props.predictions[selectedDate];
        
        if (!prediction) return;
        
        const intensity = prediction.intensity;
        const confidence = prediction.confidence;
        
        // Create enhanced circle marker
        const marker = L.circleMarker([coords[1], coords[0]], {
            radius: getRadius(intensity),
            fillColor: getColor(intensity),
            color: '#ffffff',
            weight: 2,
            opacity: 1,
            fillOpacity: 0.85
        });
        
        // Enhanced popup with your model insights
        const popupContent = `
            <div style="min-width: 220px; font-family: -apple-system, sans-serif; line-height: 1.4;">
                <h4 style="margin: 0 0 12px 0; color: #1a5f1a; border-bottom: 2px solid ${getColor(intensity)}; padding-bottom: 5px;">
                    ðŸŒ¸ ${props.location}
                </h4>
                <div style="display: grid; grid-template-columns: 1fr 1fr; gap: 8px; margin: 10px 0;">
                    <div><strong>Date:</strong></div>
                    <div>${new Date(selectedDate).toLocaleDateString()}</div>
                    
                    <div><strong>Bloom Intensity:</strong></div>
                    <div style="color: ${getColor(intensity)}; font-weight: bold;">${(intensity * 100).toFixed(1)}%</div>
                    
                    <div><strong>Confidence:</strong></div>
                    <div>${(confidence * 100).toFixed(1)}%</div>
                    
                    <div><strong>Region Type:</strong></div>
                    <div>${props.region_type}</div>
                </div>
                
                <div style="margin-top: 12px; padding: 8px; background: linear-gradient(90deg, ${getColor(intensity)}22, ${getColor(intensity)}44); 
                            border-left: 4px solid ${getColor(intensity)}; border-radius: 4px;">
                    <strong>${getBloomCategory(intensity)}</strong>
                    <div style="font-size: 0.9em; margin-top: 4px; color: #555;">
                        ${getBloomDescription(intensity)}
                    </div>
                </div>
                
                <div style="margin-top: 10px; font-size: 0.8em; color: #666; text-align: center;">
                    Powered by NASA MODIS & BloomWatch ML (RÂ²=0.92)
                </div>
            </div>
        `;
        
        marker.bindPopup(popupContent, { maxWidth: 300 });
        
        // Add hover effects
        marker.on('mouseover', function() {
            this.setStyle({
                weight: 3,
                opacity: 1
            });
        });
        
        marker.on('mouseout', function() {
            this.setStyle({
                weight: 2,
                opacity: 1
            });
        });
        
        markerLayer.addLayer(marker);
    });
}

function getBloomCategory(intensity) {
    if (intensity >= 0.9) return 'Peak Bloom Period ðŸŒº';
    if (intensity >= 0.7) return 'Very High Bloom ðŸŒ»';
    if (intensity >= 0.5) return 'High Bloom Activity ðŸŒ¼';
    if (intensity >= 0.3) return 'Moderate Bloom ðŸŒ·';
    if (intensity >= 0.1) return 'Low Bloom Activity ðŸŒ±';
    return 'Minimal Bloom ðŸƒ';
}

function getBloomDescription(intensity) {
    if (intensity >= 0.9) return 'Exceptional bloom conditions - ideal for viewing and photography';
    if (intensity >= 0.7) return 'Strong bloom activity across the region';
    if (intensity >= 0.5) return 'Good bloom conditions with scattered flowering';
    if (intensity >= 0.3) return 'Early bloom signs - some flowering beginning';
    if (intensity >= 0.1) return 'Pre-bloom conditions - vegetation preparing';
    return 'Dormant period - minimal flowering expected';
}

function setupControls() {
    const slider = document.getElementById('timeSlider');
    const dateDisplay = document.getElementById('selectedDate');
    const playButton = document.getElementById('playButton');
    
    if (!slider || !dateDisplay) return;
    
    // Configure slider
    slider.max = timeSteps.length - 1;
    slider.value = 0;
    
    // Update display
    updateDateDisplay(0);
    
    // Slider event
    slider.addEventListener('input', function() {
        currentDateIndex = parseInt(this.value);
        updateDateDisplay(currentDateIndex);
        updateMap(timeSteps[currentDateIndex]);
        updateInfoPanel(timeSteps[currentDateIndex]);
    });
    
    // Play button event (if exists)
    if (playButton) {
        playButton.addEventListener('click', toggleAnimation);
    }
}

function updateDateDisplay(index) {
    const dateDisplay = document.getElementById('selectedDate');
    const date = new Date(timeSteps[index]);
    const options = { 
        weekday: 'short', 
        year: 'numeric', 
        month: 'short', 
        day: 'numeric' 
    };
    dateDisplay.textContent = date.toLocaleDateString('en-US', options);
}

function updateInfoPanel(selectedDate) {
    if (!geojsonData) return;
    
    const features = geojsonData.features;
    const totalLocations = features.length;
    let totalIntensity = 0;
    let validPredictions = 0;
    let highBloomCount = 0;
    
    // Calculate statistics
    features.forEach(feature => {
        const prediction = feature.properties.predictions[selectedDate];
        if (prediction && prediction.intensity !== undefined) {
            totalIntensity += prediction.intensity;
            validPredictions++;
            if (prediction.intensity >= 0.7) highBloomCount++;
        }
    });
    
    const avgIntensity = validPredictions > 0 ? totalIntensity / validPredictions : 0;
    
    // Update info panel
    document.getElementById('totalLocations').textContent = totalLocations;
    document.getElementById('avgIntensity').textContent = (avgIntensity * 100).toFixed(1) + '%';
    document.getElementById('highBloomCount').textContent = highBloomCount;
    document.getElementById('modelAccuracy').textContent = '92.0%';
}

let animationInterval;
let isPlaying = false;

function toggleAnimation() {
    const playButton = document.getElementById('playButton');
    
    if (isPlaying) {
        clearInterval(animationInterval);
        playButton.textContent = 'â–¶ï¸ Play Timeline';
        isPlaying = false;
    } else {
        startAnimation();
        playButton.textContent = 'â¸ï¸ Pause';
        isPlaying = true;
    }
}

function startAnimation() {
    animationInterval = setInterval(() => {
        currentDateIndex = (currentDateIndex + 1) % timeSteps.length;
        
        document.getElementById('timeSlider').value = currentDateIndex;
        updateDateDisplay(currentDateIndex);
        updateMap(timeSteps[currentDateIndex]);
        updateInfoPanel(timeSteps[currentDateIndex]);
    }, 1500); // Change every 1.5 seconds
}

// Initialize when page loads
document.addEventListener('DOMContentLoaded', initMap);

// Add some global styles
const style = document.createElement('style');
style.textContent = `
    .leaflet-popup-content {
        margin: 8px 12px;
        line-height: 1.4;
    }
    
    .leaflet-popup-content-wrapper {
        border-radius: 8px;
        box-shadow: 0 3px 14px rgba(0,0,0,0.4);
    }
    
    #map {
        height: 100vh;
        cursor: crosshair;
    }
`;
document.head.appendChild(style);
