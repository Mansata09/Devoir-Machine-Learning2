pipeline {
    agent any

    stages {

        stage('Tests Python') {
            steps {
                bat 'python -m pytest -v'
            }
        }

        stage('Build Docker') {
            steps {
                bat 'docker build -t mon-projet-ml .'
            }
        }

    }
}