"""Regression tests for the installable PlantHealth AI interface."""

import io

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from plant_health.serving.api import create_app


class StubPredictor:
    model_version = "pwa-test"


@pytest.fixture
def client():
    with TestClient(create_app(predictor=StubPredictor())) as test_client:
        yield test_client


def test_pwa_manifest_link(client):
    response = client.get("/")
    assert response.status_code == 200
    assert 'rel="manifest"' in response.text
    assert "/static/manifest.webmanifest" in response.text


def test_pwa_camera_control(client):
    html = client.get("/").text
    assert 'id="camera-input"' in html
    assert 'id="camera-button"' in html
    assert 'capture="environment"' in html


def test_pwa_gallery_control(client):
    html = client.get("/").text
    assert 'id="image-input"' in html
    assert 'id="gallery-button"' in html


def test_pwa_installation_control(client):
    html = client.get("/").text
    assert 'id="install-button"' in html
    assert 'rel="apple-touch-icon"' in html
    assert 'rel="icon"' in html


def test_pwa_manifest_configuration(client):
    response = client.get("/static/manifest.webmanifest")
    assert response.status_code == 200
    manifest = response.json()
    assert manifest["name"] == "PlantHealth AI"
    assert manifest["display"] == "standalone"
    assert manifest["start_url"] == "/"
    assert manifest["scope"] == "/"
    assert {icon["sizes"] for icon in manifest["icons"]} == {
        "192x192", "512x512"
    }


@pytest.mark.parametrize("size", [192, 512])
def test_pwa_icon_dimensions(client, size):
    response = client.get(f"/static/icon-{size}.png")
    assert response.status_code == 200
    assert response.headers["content-type"] == "image/png"

    with Image.open(io.BytesIO(response.content)) as image:
        assert image.size == (size, size)
        assert image.format == "PNG"
        image.verify()


def test_pwa_service_worker_endpoint(client):
    response = client.get("/sw.js")
    assert response.status_code == 200
    assert "javascript" in response.headers["content-type"]
    assert response.headers["cache-control"] == "no-cache"


def test_pwa_shell_assets(client):
    assets = [
        "/",
        "/static/app.js",
        "/static/styles.css",
        "/static/manifest.webmanifest",
        "/static/icon-192.png",
        "/static/icon-512.png",
    ]

    for asset in assets:
        assert client.get(asset).status_code == 200


def test_pwa_service_worker_registration(client):
    response = client.get("/static/app.js")
    assert response.status_code == 200
    assert 'navigator.serviceWorker.register("/sw.js")' in response.text
    assert "window.isSecureContext" in response.text
    assert 'fetch("/predict"' in response.text
