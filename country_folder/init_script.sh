#!/bin/bash

pip install promoai[infrastructure,training]==5.0.3 --index-url https://${ARTIFACTORY_USER}:${ARTIFACTORY_API_KEY}@schwarzit.jfrog.io/artifactory/api/pypi/xx-sit-uapc-cop-pypi-local/simple --extra-index-url https://${ARTIFACTORY_USER}:${ARTIFACTORY_API_KEY}@schwarzit.jfrog.io/artifactory/api/pypi/pypi/simple
