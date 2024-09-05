#!/usr/bin/env python3

import os
import subprocess
import sys

NETWORK_NAME = "persona_math_shared-network"

def check_network():
    result = subprocess.run(["docker", "network", "ls"], capture_output=True, text=True)
    return NETWORK_NAME in result.stdout

def create_network():
    if check_network():
        print(f"Network {NETWORK_NAME} already exists.")
    else:
        print(f"Creating network {NETWORK_NAME}...")
        result = subprocess.run(["docker", "network", "create", NETWORK_NAME])
        if result.returncode == 0:
            print(f"Network {NETWORK_NAME} created successfully.")
        else:
            print("Failed to create network.")
            sys.exit(1)

def prune_images():
    print("Removing unused Docker images...")
    result = subprocess.run(["docker", "image", "prune", "-f"])
    if result.returncode == 0:
        print("Unused Docker images removed successfully.")
    else:
        print("Failed to remove unused Docker images.")

def compose_up(service=None):
    if service == "ollama":
        print("Bringing up ollama services...")
        subprocess.run(["docker", "compose", "-f", "compose_ollama.yaml", "up", "--build", "-d"])
    elif service == "webui":
        print("Bringing up webui services...")
        subprocess.run(["docker", "compose", "-f", "compose_openwebui.yaml", "up", "--build", "-d"])
    else:
        print("Bringing up all services...")
        subprocess.run(["docker", "compose", "-f", "compose_ollama.yaml", "up", "--build", "-d"])
        subprocess.run(["docker", "compose", "-f", "compose_openwebui.yaml", "up", "--build", "-d"])
    prune_images()
    

def compose_down(service=None):
    if service == "ollama":
        print("Bringing down ollama services...")
        subprocess.run(["docker", "compose", "-f", "compose_ollama.yaml", "down"])
    elif service == "webui":
        print("Bringing down webui services...")
        subprocess.run(["docker", "compose", "-f", "compose_openwebui.yaml", "down"])
    else:
        print("Bringing down all services...")
        subprocess.run(["docker", "compose", "-f", "compose_ollama.yaml", "down"])
        subprocess.run(["docker", "compose", "-f", "compose_openwebui.yaml", "down"])
    prune_images()

def compose_restart(service=None):
    if service == "ollama":
        print("Bringing down ollama services...")
        subprocess.run(["docker", "compose", "-f", "compose_ollama.yaml", "down"])
        subprocess.run(["docker", "compose", "-f", "compose_ollama.yaml", "up", "--build", "-d"])
    elif service == "webui":
        print("Bringing down webui services...")
        subprocess.run(["docker", "compose", "-f", "compose_openwebui.yaml", "down"])
        subprocess.run(["docker", "compose", "-f", "compose_openwebui.yaml", "up", "--build", "-d"])
    else:
        print("Bringing down all services...")
        subprocess.run(["docker", "compose", "-f", "compose_ollama.yaml", "down"])
        subprocess.run(["docker", "compose", "-f", "compose_openwebui.yaml", "down"])
        subprocess.run(["docker", "compose", "-f", "compose_ollama.yaml", "up", "--build", "-d"])
        subprocess.run(["docker", "compose", "-f", "compose_openwebui.yaml", "up", "--build", "-d"])
    prune_images()

def usage():
    print("Usage: manage_services.py {up|down} [ollama|webui]")
    sys.exit(1)

if __name__ == "__main__":
    if len(sys.argv) < 2:
        usage()

    action = sys.argv[1]
    service = sys.argv[2] if len(sys.argv) > 2 else None

    if action == "up":
        create_network()
        compose_up(service)
    elif action == "down":
        compose_down(service)
    elif action == "restart":
        compose_restart(service)
    else:
        usage()