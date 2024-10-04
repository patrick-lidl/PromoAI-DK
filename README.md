# Technical setup steps PromoAI-Asset

The necessary steps are outlined here and will be explained in more details in following sections.

0. Enable Databricks Contaner Services (dcs)
1. Copy files from country folder to your own repo
2. Change config files to fit your country/conditions
3. Set up docker repository and create docker image
4. Set up databricks files and jobs from azure pipeline

After this setup, you can run the promoai jobs either manually or schedule it to run automatically.

## Detailed descriptions

### Setup Docker Repo and Custom Docker Image Use in Databricks
- get access to docker repo for your cdsp databricks workspace by creating a NSR it4you ticket as follows: Header: "Custom Docker in PromoAI INT project" Text: "Hi Team, please enable to build custom docker images for databricks clusters in the UAPC project cdsp<NAT>. This is required within the INT project PromoAI and is coordinated with eric_henri.fischer@lidl.com". Also add eric_henri.fischer@lidl.com to the watch list
- a workspace admin (usually DnA NAT lead) then needs to activate the custom docker image support in databricks as follows:
   - install databricks CLI (newer go version required that can be installed via homebrew): https://docs.databricks.com/en/dev-tools/cli/install.html
   - configure databricks cli by providing your host workspace url and token: databricks configure --token. The config file under ~/.databrickscfg should look sth. like this:
      - host = https://adb-<your_workspace_id>.azuredatabricks.net/
      - token = <your_token>
   - enable docker image support in your workspace: https://docs.databricks.com/en/compute/custom-containers.html#enable-container-services
   - if you encounter an connection error (e.g., that your ip address is blocked), then add a rule in proxifier for databricks with:
      - Applications = databricks*
      - Target Ports = 443
      - Action = Proxy SOCKS5 se1-mwg-p03.schwarz:1080
- if you have problems setting up docker, please reach out to the cop ops platforms teams channel

### Copy files from country folder to your own repo (1)

This folder contains the following files that you will need later:
- config templates
- azure pipelines
- dockerfile
- run_pipeline.py

The files/folders in the country_folder should be placed at root-level for your own repo.

### Change yaml files to fit your country/conditions (2)

The yaml-files in azure-pipelines need to be adapted to your own workspace. for this make the following changes:
- set projectId (e.g. cdspse)
- set projectCoutnry (most repos have the xx-prefix nowadays, but obver time there were multiple naming standards)
- check if the pattern of ARTIFACTORY_NAME (line 104 in build_docker.yaml) matches the name of your docker repo (best to check on jfrog)

### Set up docker repository and create docker image (3)

The docker repository for your workspace (in case it does not yet exist), has to be ordered via an NSR.

After receiving access to your own docker repo you can build the necessary docker image (databricks runtime + STAN).

Steps:
1. prepare pipeline (ADO -> pipelines -> New Pipeline -> Azure Git Repo -> Your Repo -> Existing YAML file -> azure_pipelines/build_docker.yaml)
2. run the pipeline on a reasonable tag (either a number or semver are reasonable choices)

In case you have problems or receive errors, which you cannot solve yourself reach out to the promoai-asset-team (see authors section in pyproject.toml)

### Set up databricks files and jobs from azure pipeline (4)

Steps:
1. Replace the docker-image-path in clusters.yml.template by the path to your own builded image.
2. prepare pipeline (ADO -> pipelines -> New Pipeline -> Azure Git Repo -> Your Repo -> Existing YAML file -> azure_pipelines/deploy_databricks_resources.yaml)
3. run pipeline on chosen Stage

### Adjust PromoAI Asset to your own country
- WIP: @Ivan Klimcak, @Ivan Mitkov, please document here (if images are necessary, you can also document it in the profo wiki in azure devops https://dev.azure.com/schwarzit/schwarzit.uapc-profo/_wiki/wikis/schwarzit.uapc-profo.wiki/18332/02_Documentation)
- make sure environment variables are available (snowflake pw, databricks token, azure blob storage account url/tenant ID/client ID, azure secret, jfrog rtf user/api key)
- adjust configs in src/promoai/config:
   - data_manager (is it in infrastructure_api?)
   - Pipeline.yml
   - PriceIndex.yml
   - ProcessApt.yml
   - Promo.yml
   - PromoPotential.yml
   - clusters.yml
   - jobs.yml
- Implement own AptPreprocessing Pipeline
   - TODO
