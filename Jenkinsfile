pipeline {
    agent any

    stages {
        stage('Tests Python') {
            steps {
                bat '"C:\\Users\\Fatou Ndiaye\\AppData\\Local\\Microsoft\\WindowsApps\\python.exe" -m pytest -v'
            }
        }

        stage('Build Docker') {
            steps {
                bat 'docker build -t mon-projet-ml .'
            }
        }
    }
}