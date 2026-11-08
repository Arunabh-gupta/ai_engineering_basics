#!/bin/bash

# Exit immediately if a command exits with a non-zero status
set -e

echo "==> Checking for Redis installation..."
if ! command -v redis-server &> /dev/null; then
    echo "Redis is not installed. Attempting to install..."
    if command -v apt-get &> /dev/null; then
        sudo apt-get update
        sudo apt-get install -y redis-server
    elif command -v dnf &> /dev/null; then
        sudo dnf install -y redis
    elif command -v yum &> /dev/null; then
        sudo yum install -y redis
    else
        echo "Error: Unsupported package manager. Please install Redis manually."
        exit 1
    fi
else
    echo "Redis is already installed."
fi

echo "==> Determining service manager..."
if command -v systemctl &> /dev/null; then
    echo "Using systemd to manage Redis..."
    
    # Enable and start the service
    sudo systemctl enable redis-server || sudo systemctl enable redis
    sudo systemctl start redis-server || sudo systemctl start redis
    
    echo "==> Verifying Redis status..."
    sudo systemctl status redis-server || sudo systemctl status redis
else
    echo "systemd not found. Starting Redis server manually in the background..."
    redis-server --daemonize yes
fi

echo "==> Testing Redis connection..."
if redis-cli ping | grep -q "PONG"; then
    echo "SUCCESS: Redis is up and running locally!"
else
    echo "WARNING: Redis started, but the ping check failed. Please check logs."
fi
