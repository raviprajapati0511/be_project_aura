import { useEffect, useMemo, useRef, useState } from "react";
import L from "leaflet";
import "leaflet/dist/leaflet.css";

const MAPBOX_TOKEN = import.meta.env.VITE_MAPBOX_TOKEN || "";
const MAP_STYLE = import.meta.env.VITE_MAP_STYLE || "mapbox://styles/mapbox/dark-v11";

const PUNE_CENTER = [18.545, 73.845];
const numberFmt = new Intl.NumberFormat("en-US", { maximumFractionDigits: 1 });

function fmt(value, suffix = "") {
  if (value === null || value === undefined || !Number.isFinite(Number(value))) return "—";
  return `${numberFmt.format(Number(value))}${suffix}`;
}

const TILE_LAYERS = {
  street: {
    url: "https://tile.openstreetmap.org/{z}/{x}/{y}.png",
    attribution: "&copy; OpenStreetMap contributors",
  },
  voyager: {
    url: "https://{s}.basemaps.cartocdn.com/rastertiles/voyager/{z}/{x}/{y}{r}.png",
    attribution: "&copy; OpenStreetMap &copy; CARTO",
  },
  dark: {
    url: "https://{s}.basemaps.cartocdn.com/dark_all/{z}/{x}/{y}{r}.png",
    attribution: "&copy; OpenStreetMap &copy; CARTO",
  },
};

function statusTone(vehicle, isSelected, inference) {
  const label = isSelected ? inference?.reasoning?.label : vehicle?.reasoning_label;
  if (label === "suspected_attack") return "danger";
  if (label === "component_fault" || label === "sensor_or_communication_fault" || vehicle?.reasoning_status === "investigate") {
    return "warn";
  }
  return "ok";
}

function makeVehicleIcon(vehicleId, tone, isSelected) {
  const shortId = String(vehicleId || "EV").replace("EV-AURA-", "");
  return L.divIcon({
    className: "aura-map-marker-wrap",
    html: `<div class="aura-map-pin ${tone} ${isSelected ? "is-active" : ""}"><span>${shortId}</span></div>`,
    iconSize: isSelected ? [34, 34] : [26, 26],
    iconAnchor: isSelected ? [17, 17] : [13, 13],
  });
}

function makeChargerIcon() {
  return L.divIcon({
    className: "aura-map-marker-wrap",
    html: `<div class="aura-charger-pin" title="Pune EV Charging Station">⚡</div>`,
    iconSize: [18, 18],
    iconAnchor: [9, 9],
  });
}

export function LiveRouteMap({ telemetry, path, fleetVehicles = [], puneStations = [], inference, onSelectVehicle }) {
  const hasMapboxToken = Boolean(MAPBOX_TOKEN && !MAPBOX_TOKEN.includes("YOUR_MAPBOX"));
  const [tileMode, setTileMode] = useState("street");
  const [followMode, setFollowMode] = useState(false);
  const [showChargers, setShowChargers] = useState(true);
  const [tilesLoaded, setTilesLoaded] = useState(0);
  const [tileError, setTileError] = useState(false);

  const mapNodeRef = useRef(null);
  const leafletMapRef = useRef(null);
  const tileLayerRef = useRef(null);
  const routeLineRef = useRef(null);
  const routeGlowRef = useRef(null);
  const fleetMarkersRef = useRef(new Map());
  const chargerMarkersRef = useRef([]);
  const mapboxRef = useRef(null);
  const mapboxMarkerRef = useRef(null);
  const hasAutoFittedRef = useRef(false);

  const validCoords = useMemo(
    () =>
      path
        .filter((p) => Number.isFinite(Number(p.latitude)) && Number.isFinite(Number(p.longitude)) && Number(p.latitude) < 25 && Number(p.longitude) > 65)
        .map((p) => [Number(p.latitude), Number(p.longitude)]),
    [path],
  );

  const hasCurrentCoord =
    telemetry &&
    Number.isFinite(Number(telemetry.latitude)) &&
    Number.isFinite(Number(telemetry.longitude)) &&
    Number(telemetry.latitude) < 25 &&
    Number(telemetry.longitude) > 65;

  // Optional Mapbox GL path if user provides a real VITE_MAPBOX_TOKEN
  useEffect(() => {
    if (!hasMapboxToken || !mapNodeRef.current || mapboxRef.current) return undefined;
    let cancelled = false;
    let map;
    Promise.all([import("mapbox-gl"), import("mapbox-gl/dist/mapbox-gl.css")])
      .then(([{ default: mapboxgl }]) => {
        if (cancelled || !mapNodeRef.current) return;
        mapboxgl.accessToken = MAPBOX_TOKEN;
        const center = hasCurrentCoord
          ? [Number(telemetry.longitude), Number(telemetry.latitude)]
          : [PUNE_CENTER[1], PUNE_CENTER[0]];
        map = new mapboxgl.Map({
          container: mapNodeRef.current,
          style: MAP_STYLE,
          center,
          zoom: 12,
          attributionControl: false,
        });
        mapboxRef.current = map;
        map.addControl(new mapboxgl.NavigationControl({ showCompass: false }), "bottom-right");
        mapboxMarkerRef.current = new mapboxgl.Marker({ color: "#22c9a2" }).setLngLat(center).addTo(map);
        map.on("load", () => {
          map.addSource("telemetry-path", {
            type: "geojson",
            data: { type: "Feature", geometry: { type: "LineString", coordinates: [] } },
          });
          map.addLayer({
            id: "telemetry-path-line",
            type: "line",
            source: "telemetry-path",
            paint: { "line-color": "#22c9a2", "line-width": 3.5, "line-opacity": 0.85 },
          });
        });
      })
      .catch((err) => console.error("Mapbox load error:", err));

    return () => {
      cancelled = true;
      map?.remove();
      mapboxRef.current = null;
      mapboxMarkerRef.current = null;
    };
  }, [hasMapboxToken]);

  useEffect(() => {
    if (!hasMapboxToken || !hasCurrentCoord || !mapboxRef.current || !mapboxMarkerRef.current) return;
    const pt = [Number(telemetry.longitude), Number(telemetry.latitude)];
    mapboxMarkerRef.current.setLngLat(pt);
    if (followMode) mapboxRef.current.easeTo({ center: pt, duration: 450 });
  }, [hasMapboxToken, telemetry?.latitude, telemetry?.longitude, hasCurrentCoord, followMode]);

  useEffect(() => {
    const map = mapboxRef.current;
    if (!hasMapboxToken || !map?.isStyleLoaded()) return;
    const source = map.getSource("telemetry-path");
    if (!source) return;
    source.setData({
      type: "Feature",
      geometry: { type: "LineString", coordinates: validCoords.map(([lat, lon]) => [lon, lat]) },
    });
  }, [hasMapboxToken, validCoords]);

  // Token-free Leaflet interactive street map centered on Pune, India
  useEffect(() => {
    if (hasMapboxToken || !mapNodeRef.current || leafletMapRef.current) return undefined;
    const initial = hasCurrentCoord
      ? [Number(telemetry.latitude), Number(telemetry.longitude)]
      : PUNE_CENTER;
    const map = L.map(mapNodeRef.current, {
      center: initial,
      zoom: 12,
      zoomControl: true,
      attributionControl: true,
    });
    const glow = L.polyline([], { color: "#138a72", weight: 8, opacity: 0.25 }).addTo(map);
    const line = L.polyline([], { color: "#1ab896", weight: 4, opacity: 0.95 }).addTo(map);

    leafletMapRef.current = map;
    routeGlowRef.current = glow;
    routeLineRef.current = line;

    const ro = new ResizeObserver(() => map.invalidateSize());
    ro.observe(mapNodeRef.current);
    const timer = setTimeout(() => map.invalidateSize(), 200);

    return () => {
      clearTimeout(timer);
      ro.disconnect();
      fleetMarkersRef.current.forEach((m) => m.remove());
      fleetMarkersRef.current.clear();
      chargerMarkersRef.current.forEach((m) => m.remove());
      chargerMarkersRef.current = [];
      map.remove();
      leafletMapRef.current = null;
      tileLayerRef.current = null;
      routeLineRef.current = null;
      routeGlowRef.current = null;
    };
  }, [hasMapboxToken]);

  useEffect(() => {
    const map = leafletMapRef.current;
    if (hasMapboxToken || !map) return;
    if (tileLayerRef.current) tileLayerRef.current.remove();
    setTileError(false);
    const cfg = TILE_LAYERS[tileMode] || TILE_LAYERS.street;
    const layer = L.tileLayer(cfg.url, {
      attribution: cfg.attribution,
      maxZoom: 19,
    });
    layer.on("tileload", () => setTilesLoaded((n) => n + 1));
    layer.on("tileerror", () => {
      setTileError(true);
      if (tileMode === "street") setTileMode("voyager");
    });
    layer.addTo(map);
    tileLayerRef.current = layer;
  }, [tileMode, hasMapboxToken]);

  useEffect(() => {
    const map = leafletMapRef.current;
    if (hasMapboxToken || !map) return;
    routeGlowRef.current?.setLatLngs(validCoords);
    routeLineRef.current?.setLatLngs(validCoords);
    if (followMode && hasCurrentCoord) {
      map.panTo([Number(telemetry.latitude), Number(telemetry.longitude)], {
        animate: true,
        duration: 0.45,
      });
    }
  }, [hasMapboxToken, validCoords, followMode, hasCurrentCoord, telemetry?.latitude, telemetry?.longitude]);

  // Plot Kaggle Pune EV charging stations
  useEffect(() => {
    const map = leafletMapRef.current;
    if (hasMapboxToken || !map) return;
    chargerMarkersRef.current.forEach((m) => m.remove());
    chargerMarkersRef.current = [];
    if (!showChargers || !puneStations.length) return;
    const icon = makeChargerIcon();
    for (const s of puneStations) {
      const marker = L.marker([Number(s.latitude), Number(s.longitude)], { icon, zIndexOffset: 20 }).addTo(map);
      marker.bindTooltip(`<strong>⚡ ${s.name}</strong><br/>${s.address}<br/>${s.charger_kw} kW · ${s.source}`, {
        direction: "top",
        offset: [0, -8],
      });
      chargerMarkersRef.current.push(marker);
    }
  }, [hasMapboxToken, puneStations, showChargers]);

  // Plot all 5 vehicles independently across Pune corridors
  useEffect(() => {
    const map = leafletMapRef.current;
    if (hasMapboxToken || !map) return;

    const vehiclesToPlot = new Map();
    for (const v of fleetVehicles) {
      if (Number.isFinite(Number(v.latitude)) && Number.isFinite(Number(v.longitude)) && Number(v.latitude) < 25) {
        vehiclesToPlot.set(v.vehicle_id, v);
      }
    }
    if (telemetry?.vehicle_id && hasCurrentCoord) {
      vehiclesToPlot.set(telemetry.vehicle_id, {
        ...(vehiclesToPlot.get(telemetry.vehicle_id) || {}),
        ...telemetry,
      });
    }

    const activeIds = new Set(vehiclesToPlot.keys());
    for (const [id, marker] of fleetMarkersRef.current.entries()) {
      if (!activeIds.has(id)) {
        marker.remove();
        fleetMarkersRef.current.delete(id);
      }
    }

    const allPts = [];
    for (const [id, v] of vehiclesToPlot.entries()) {
      const pos = [Number(v.latitude), Number(v.longitude)];
      allPts.push(pos);
      const isSelected = id === telemetry?.vehicle_id;
      const tone = statusTone(v, isSelected, inference);
      const icon = makeVehicleIcon(id, tone, isSelected);
      const tooltipHtml = `<strong>${id}</strong><br/>SoC ${fmt(v.soc_reported, "%")} · ${fmt(v.speed_kmh, " km/h")}`;

      let marker = fleetMarkersRef.current.get(id);
      if (!marker) {
        marker = L.marker(pos, { icon, zIndexOffset: isSelected ? 500 : 100 }).addTo(map);
        marker.bindTooltip(tooltipHtml, { direction: "top", offset: [0, -12] });
        marker.on("click", () => {
          setFollowMode(true);
          onSelectVehicle?.(v);
        });
        fleetMarkersRef.current.set(id, marker);
      } else {
        marker.setLatLng(pos);
        marker.setIcon(icon);
        marker.setZIndexOffset(isSelected ? 500 : 100);
        marker.setTooltipContent(tooltipHtml);
      }
    }

    // Fit full Pune fleet view once on first load so all 5 separate cars are visible immediately
    if (!hasAutoFittedRef.current && allPts.length >= 2) {
      hasAutoFittedRef.current = true;
      map.fitBounds(L.latLngBounds(allPts), { padding: [36, 36], maxZoom: 13 });
    }
  }, [hasMapboxToken, fleetVehicles, telemetry, hasCurrentCoord, inference, onSelectVehicle]);

  const fitFleetBounds = () => {
    const map = leafletMapRef.current;
    if (!map) return;
    const pts = [];
    for (const v of fleetVehicles) {
      if (Number.isFinite(Number(v.latitude)) && Number.isFinite(Number(v.longitude)) && Number(v.latitude) < 25) {
        pts.push([Number(v.latitude), Number(v.longitude)]);
      }
    }
    if (pts.length >= 2) {
      setFollowMode(false);
      map.fitBounds(L.latLngBounds(pts), { padding: [36, 36], maxZoom: 13 });
    } else if (validCoords.length >= 2) {
      setFollowMode(false);
      map.fitBounds(L.latLngBounds(validCoords), { padding: [36, 36], maxZoom: 14 });
    }
  };

  return (
    <section className="panel map-panel">
      <div className="panel-heading map-heading">
        <div>
          <div className="eyebrow">PUNE FLEET GPS · KAGGLE CHARGING INFRASTRUCTURE</div>
          <h2>Pune live fleet map</h2>
        </div>
        <div className="map-controls">
          {!hasMapboxToken && (
            <>
              <button
                type="button"
                className={`utility-button map-btn ${followMode ? "primary" : ""}`}
                onClick={() => setFollowMode((f) => !f)}
              >
                {followMode ? "Following" : "Follow"}
              </button>
              <button type="button" className="utility-button map-btn" onClick={fitFleetBounds}>
                Fit Pune Fleet
              </button>
              <button
                type="button"
                className={`utility-button map-btn ${showChargers ? "primary" : ""}`}
                onClick={() => setShowChargers((c) => !c)}
              >
                ⚡ Chargers ({puneStations.length})
              </button>
              <button
                type="button"
                className="utility-button map-btn"
                onClick={() => setTileMode((m) => (m === "street" ? "dark" : m === "dark" ? "voyager" : "street"))}
              >
                {tileMode === "street" ? "Dark" : tileMode === "dark" ? "Voyager" : "OSM"}
              </button>
            </>
          )}
          <span className="map-live">
            <i />
            {hasMapboxToken ? "Mapbox Live" : tileError && tilesLoaded === 0 ? "Tiles Retrying" : "Pune OSM Live"}
          </span>
        </div>
      </div>

      <div className="map-canvas">
        <div ref={mapNodeRef} className="mapbox-canvas" />
        <div className="map-coordinate">
          {hasCurrentCoord
            ? `${Number(telemetry.latitude).toFixed(4)}°N, ${Number(telemetry.longitude).toFixed(4)}°E · ${validCoords.length} pts`
            : "Pune, IN · Awaiting GPS"}
        </div>
      </div>

      <div className="map-footer">
        <div>
          <span className="footer-label">VEHICLE</span>
          <strong>{telemetry?.vehicle_id || "No vehicle selected"}</strong>
        </div>
        <div>
          <span className="footer-label">SPEED</span>
          <strong>{fmt(telemetry?.speed_kmh, " km/h")}</strong>
        </div>
        <div>
          <span className="footer-label">ODOMETER</span>
          <strong>{fmt(telemetry?.odometer_km, " km")}</strong>
        </div>
      </div>
    </section>
  );
}
