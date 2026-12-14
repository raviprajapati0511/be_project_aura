import { useEffect, useMemo, useRef, useState } from "react";
import L from "leaflet";
import "leaflet/dist/leaflet.css";

const MAPBOX_TOKEN = import.meta.env.VITE_MAPBOX_TOKEN || "";
const MAP_STYLE = import.meta.env.VITE_MAP_STYLE || "mapbox://styles/mapbox/dark-v11";

const PUNE_CENTER = [18.545, 73.845];
const CORRIDOR_NAMES = {
  "EV-AURA-001": "Dighi (AIT) → Viman Nagar → Station",
  "EV-AURA-002": "Hinjewadi → Baner → Pune Univ",
  "EV-AURA-003": "Shivajinagar → FC Rd → Karve Nagar",
  "EV-AURA-004": "Hadapsar → Kondhwa → Swargate",
  "EV-AURA-005": "Nigdi → Pimpri → Bhosari → Moshi",
};

const numberFmt = new Intl.NumberFormat("en-US", { maximumFractionDigits: 1 });

function fmt(value, suffix = "") {
  if (value === null || value === undefined || !Number.isFinite(Number(value))) return "—";
  return `${numberFmt.format(Number(value))}${suffix}`;
}

const TILE_MODES = {
  satellite: {
    label: "Satellite",
    layers: [
      {
        url: "https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}",
        attribution: "Imagery &copy; Esri, Maxar, Earthstar Geographics",
      },
      {
        url: "https://server.arcgisonline.com/ArcGIS/rest/services/Reference/World_Transportation/MapServer/tile/{z}/{y}/{x}",
        attribution: "",
      },
      {
        url: "https://server.arcgisonline.com/ArcGIS/rest/services/Reference/World_Boundaries_and_Places/MapServer/tile/{z}/{y}/{x}",
        attribution: "",
      },
    ],
  },
  street: {
    label: "Google-Style Street",
    layers: [
      {
        url: "https://server.arcgisonline.com/ArcGIS/rest/services/World_Street_Map/MapServer/tile/{z}/{y}/{x}",
        attribution: "Streets &copy; Esri &amp; OpenStreetMap",
      },
    ],
  },
  dark: {
    label: "Dark",
    layers: [
      {
        url: "https://{s}.basemaps.cartocdn.com/dark_all/{z}/{x}/{y}{r}.png",
        attribution: "&copy; OpenStreetMap &copy; CARTO",
      },
    ],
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
    iconSize: isSelected ? [36, 36] : [26, 26],
    iconAnchor: isSelected ? [18, 18] : [13, 13],
  });
}

function makeChargerIcon() {
  return L.divIcon({
    className: "aura-map-marker-wrap",
    html: `<div class="aura-charger-pin" title="Pune EV Charging Station">⚡</div>`,
    iconSize: [19, 19],
    iconAnchor: [9, 9],
  });
}

export function LiveRouteMap({
  telemetry,
  path,
  vehicles = [],
  fleetVehicles = [],
  puneStations = [],
  puneRoutes = {},
  inference,
  onSelectVehicle,
}) {
  const hasMapboxToken = Boolean(MAPBOX_TOKEN && !MAPBOX_TOKEN.includes("YOUR_MAPBOX"));
  const [tileMode, setTileMode] = useState("satellite");
  const [followMode, setFollowMode] = useState(true);
  const [showAllFleet, setShowAllFleet] = useState(false);
  const [showChargers, setShowChargers] = useState(true);
  const [tilesLoaded, setTilesLoaded] = useState(0);

  const mapNodeRef = useRef(null);
  const leafletMapRef = useRef(null);
  const activeTileLayersRef = useRef([]);
  const corridorLineRef = useRef(null);
  const routeGlowRef = useRef(null);
  const routeLineRef = useRef(null);
  const fleetMarkersRef = useRef(new Map());
  const chargerMarkersRef = useRef([]);
  const lastVehicleIdRef = useRef("");
  const mapboxRef = useRef(null);
  const mapboxMarkerRef = useRef(null);

  const activeVehicleId = telemetry?.vehicle_id || vehicles[0] || "EV-AURA-001";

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

  // Optional Mapbox GL path if user configures a real VITE_MAPBOX_TOKEN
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
          zoom: 15,
          attributionControl: false,
        });
        mapboxRef.current = map;
        map.addControl(new mapboxgl.NavigationControl({ showCompass: false }), "bottom-right");
        mapboxMarkerRef.current = new mapboxgl.Marker({ color: "#22c9a2" }).setLngLat(center).addTo(map);
      })
      .catch((err) => console.error("Mapbox load error:", err));

    return () => {
      cancelled = true;
      map?.remove();
      mapboxRef.current = null;
      mapboxMarkerRef.current = null;
    };
  }, [hasMapboxToken]);

  // Token-free realistic Satellite Hybrid + Street Leaflet map
  useEffect(() => {
    if (hasMapboxToken || !mapNodeRef.current || leafletMapRef.current) return undefined;
    const initial = hasCurrentCoord
      ? [Number(telemetry.latitude), Number(telemetry.longitude)]
      : PUNE_CENTER;
    const map = L.map(mapNodeRef.current, {
      center: initial,
      zoom: 15,
      zoomControl: true,
      attributionControl: true,
    });
    const corridor = L.polyline([], {
      color: "#94a3b8",
      weight: 3,
      opacity: 0.65,
      dashArray: "6 6",
    }).addTo(map);
    const glow = L.polyline([], { color: "#138a72", weight: 9, opacity: 0.35 }).addTo(map);
    const line = L.polyline([], { color: "#22e6bc", weight: 4.5, opacity: 1.0 }).addTo(map);

    leafletMapRef.current = map;
    corridorLineRef.current = corridor;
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
      activeTileLayersRef.current.forEach((l) => l.remove());
      activeTileLayersRef.current = [];
      map.remove();
      leafletMapRef.current = null;
    };
  }, [hasMapboxToken]);

  // Switch between Satellite Hybrid (Google-Maps-style), Street, and Dark layers
  useEffect(() => {
    const map = leafletMapRef.current;
    if (hasMapboxToken || !map) return;
    activeTileLayersRef.current.forEach((l) => l.remove());
    activeTileLayersRef.current = [];

    const cfg = TILE_MODES[tileMode] || TILE_MODES.satellite;
    cfg.layers.forEach((spec, idx) => {
      const layer = L.tileLayer(spec.url, {
        attribution: spec.attribution,
        maxZoom: 19,
        zIndex: idx + 1,
      });
      if (idx === 0) {
        layer.on("tileload", () => setTilesLoaded((n) => n + 1));
      }
      layer.addTo(map);
      activeTileLayersRef.current.push(layer);
    });
  }, [tileMode, hasMapboxToken]);

  // Update the selected car's road corridor & live trail; zoom directly onto that car when switched
  useEffect(() => {
    const map = leafletMapRef.current;
    if (hasMapboxToken || !map) return;
    const planned = puneRoutes[activeVehicleId] || [];
    corridorLineRef.current?.setLatLngs(planned);
    routeGlowRef.current?.setLatLngs(validCoords);
    routeLineRef.current?.setLatLngs(validCoords);

    const switchedVehicle = lastVehicleIdRef.current !== activeVehicleId;
    if (switchedVehicle && hasCurrentCoord) {
      lastVehicleIdRef.current = activeVehicleId;
      setFollowMode(true);
      map.setView([Number(telemetry.latitude), Number(telemetry.longitude)], 15, { animate: true });
    } else if (!showAllFleet && followMode && hasCurrentCoord) {
      map.panTo([Number(telemetry.latitude), Number(telemetry.longitude)], { animate: true, duration: 0.45 });
    }
  }, [hasMapboxToken, activeVehicleId, puneRoutes, validCoords, followMode, showAllFleet, hasCurrentCoord, telemetry?.latitude, telemetry?.longitude]);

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

  // Render EITHER only the selected car (default separate view) OR all 5 cars when toggled
  useEffect(() => {
    const map = leafletMapRef.current;
    if (hasMapboxToken || !map) return;

    const vehiclesToPlot = new Map();
    if (showAllFleet) {
      for (const v of fleetVehicles) {
        if (Number.isFinite(Number(v.latitude)) && Number.isFinite(Number(v.longitude)) && Number(v.latitude) < 25) {
          vehiclesToPlot.set(v.vehicle_id, v);
        }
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

    for (const [id, v] of vehiclesToPlot.entries()) {
      const pos = [Number(v.latitude), Number(v.longitude)];
      const isSelected = id === activeVehicleId;
      const tone = statusTone(v, isSelected, inference);
      const icon = makeVehicleIcon(id, tone, isSelected);
      const tooltipHtml = `<strong>${id}</strong><br/>${CORRIDOR_NAMES[id] || "Pune Corridor"}<br/>SoC ${fmt(v.soc_reported, "%")} · ${fmt(v.speed_kmh, " km/h")}`;

      let marker = fleetMarkersRef.current.get(id);
      if (!marker) {
        marker = L.marker(pos, { icon, zIndexOffset: isSelected ? 500 : 100 }).addTo(map);
        marker.bindTooltip(tooltipHtml, { direction: "top", offset: [0, -12] });
        marker.on("click", () => {
          setShowAllFleet(false);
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
  }, [hasMapboxToken, showAllFleet, fleetVehicles, telemetry, hasCurrentCoord, activeVehicleId, inference, onSelectVehicle]);

  const toggleFleetView = () => {
    const map = leafletMapRef.current;
    const next = !showAllFleet;
    setShowAllFleet(next);
    if (!map) return;
    if (next) {
      const pts = fleetVehicles
        .filter((v) => Number.isFinite(Number(v.latitude)) && Number.isFinite(Number(v.longitude)) && Number(v.latitude) < 25)
        .map((v) => [Number(v.latitude), Number(v.longitude)]);
      if (pts.length >= 2) {
        setFollowMode(false);
        map.fitBounds(L.latLngBounds(pts), { padding: [36, 36], maxZoom: 13 });
      }
    } else if (hasCurrentCoord) {
      setFollowMode(true);
      map.setView([Number(telemetry.latitude), Number(telemetry.longitude)], 15, { animate: true });
    }
  };

  const carList = vehicles.length ? vehicles : ["EV-AURA-001", "EV-AURA-002", "EV-AURA-003", "EV-AURA-004", "EV-AURA-005"];

  return (
    <section className="panel map-panel">
      <div className="panel-heading map-heading">
        <div>
          <div className="eyebrow">SEPARATE PER-VEHICLE ROAD VIEW · {CORRIDOR_NAMES[activeVehicleId] || "PUNE, INDIA"}</div>
          <h2>{activeVehicleId} live map</h2>
        </div>
        <div className="map-controls">
          {!hasMapboxToken && (
            <>
              <button
                type="button"
                className={`utility-button map-btn ${followMode && !showAllFleet ? "primary" : ""}`}
                onClick={() => {
                  setShowAllFleet(false);
                  setFollowMode((f) => !f);
                  if (hasCurrentCoord && leafletMapRef.current) {
                    leafletMapRef.current.setView([Number(telemetry.latitude), Number(telemetry.longitude)], 15, { animate: true });
                  }
                }}
              >
                {followMode ? "Locked on Car" : "Focus Car"}
              </button>
              <button
                type="button"
                className={`utility-button map-btn ${showAllFleet ? "primary" : ""}`}
                onClick={toggleFleetView}
              >
                {showAllFleet ? "Single Car" : "All 5 Cars"}
              </button>
              <button
                type="button"
                className={`utility-button map-btn ${showChargers ? "primary" : ""}`}
                onClick={() => setShowChargers((c) => !c)}
              >
                ⚡ ({puneStations.length})
              </button>
              <button
                type="button"
                className="utility-button map-btn"
                onClick={() => setTileMode((m) => (m === "satellite" ? "street" : m === "street" ? "dark" : "satellite"))}
              >
                {tileMode === "satellite" ? "Street View" : tileMode === "street" ? "Dark View" : "Satellite View"}
              </button>
            </>
          )}
          <span className="map-live">
            <i />
            {hasMapboxToken ? "Mapbox Live" : tilesLoaded > 0 ? `${TILE_MODES[tileMode].label} Live` : "Loading Map"}
          </span>
        </div>
      </div>

      <div className="car-view-tabs" role="tablist" aria-label="Separate car map views">
        {carList.map((vid) => {
          const vObj = fleetVehicles.find((item) => item.vehicle_id === vid) || { vehicle_id: vid };
          const active = vid === activeVehicleId;
          return (
            <button
              key={vid}
              type="button"
              role="tab"
              aria-selected={active}
              className={`car-tab-btn ${active ? "active" : ""}`}
              onClick={() => {
                setShowAllFleet(false);
                setFollowMode(true);
                onSelectVehicle?.(vObj);
              }}
            >
              <strong>{vid.replace("EV-AURA-", "Car ")}</strong>
              <span>{CORRIDOR_NAMES[vid]?.split(" → ")[0] || "Pune"}</span>
            </button>
          );
        })}
      </div>

      <div className="map-canvas">
        <div ref={mapNodeRef} className="mapbox-canvas" />
        <div className="map-coordinate">
          {hasCurrentCoord
            ? `${activeVehicleId} · ${Number(telemetry.latitude).toFixed(4)}°N, ${Number(telemetry.longitude).toFixed(4)}°E · ${validCoords.length} road pts`
            : "Pune, IN · Awaiting GPS"}
        </div>
      </div>

      <div className="map-footer">
        <div>
          <span className="footer-label">ACTIVE VEHICLE</span>
          <strong>{telemetry?.vehicle_id || activeVehicleId}</strong>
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
