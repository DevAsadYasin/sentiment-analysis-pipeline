#!/bin/bash

# Git Setup Script
# This script helps set up git configuration for the project

echo "🔧 Setting up Git repository..."

# Check if git is initialized
if [ ! -d ".git" ]; then
    echo "❌ Git repository not found. Please run 'git init' first."
    exit 1
fi

# Set up environment configuration
if [ ! -f ".env" ]; then
    echo "📋 Creating .env file from example..."
    cp .env.example .env
    echo "✅ Created .env file. Please edit it with your configuration."
else
    echo "✅ .env file already exists"
fi

# Add all files to staging
echo "📁 Adding files to git..."
git add .

# Show status
echo ""
echo "📊 Git Status:"
git status

echo ""
echo "🚀 Ready to commit! Next steps:"
echo "1. Review the files to be committed above"
echo "2. Run: git commit -m 'Initial commit: ML sentiment analysis pipeline'"
echo "3. Add remote repository: git remote add origin <your-repo-url>"
echo "4. Push to remote: git push -u origin main"
echo ""
echo "📝 Environment configuration:"
echo "- Edit .env file for your local settings"
echo "- .env file is ignored by git for security"
echo "- .env.example shows all available configuration options"
