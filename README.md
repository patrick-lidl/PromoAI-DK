[[_TOC_]]

This repository is the PromoAI Asset for predicting the demand of articles in promotions. This readme describes how to
set up the project and addresses general questions.

In addition to this readme you will find further content [here](https://schwarzit.sharepoint.com/:f:/t/LidlAnalytics/EtnxuX4_SzVHuvRxIUYxUDwBs16PJAUd7-B28Pdx0Wl19A?e=TEhpjH) (like video from the intro sesion).

**Please use the [Promotion Forecasting INT-NAT JF](https://teams.microsoft.com/l/meetup-join/19%3ameeting_ZjU2MWFmNWQtNGQ1NC00MmM4LWFiMDQtNDg4MWViY2U5MDcx%40thread.v2/0?context=%7b%22Tid%22%3a%22d04f4717-5a6e-4b98-b3f9-6918e0385f4c%22%2c%22Oid%22%3a%229b823e69-231d-400f-b356-9fdebb7b9265%22%7d) meeting or chat if you face propblem with the set-up.**

# What is the PromoAI Asset used for?
You can use the asset to estimate the demand of promotions that are planned in the future. Also, the price demand elasticities are modeled which facilitates to find the "right" price for a promotion depending on what you want to optimize (e.g., margin or turnover).

# Technical setup steps PromoAI-Asset (Databricks)

The necessary steps are outlined here and will be explained in more details in following sections.

0. Create Azure Blob Storage Container named "promoai".
1. Enable Databricks Container Services (dcs)
2. Copy files from country folder to your own repo
3. Change config files to fit your country/conditions
4. Set up docker repository and create docker image
5. Set up databricks files and jobs from azure pipeline
6. Create a Cluster on Databricks
7. Test Docker Image
8. Adjust PromoAI Asset to your country
9. Train Model
10. Predict with Model

After this setup, you can run the promoai jobs either manually or schedule it to run automatically.

### 0. Create Azure Blob Storage Container named "promoai" in your Azure Storage Account of your cdsp project in all stages dev, qas, prod

### 1. Enable Docker Repo + Databricks Contaner Services

- (if you already have a docker repo, skip this step): get access to docker repo for your cdsp workspace, please reach out to your CoP Platform contacts, so they can create a NSR it4you ticket for you. 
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

#### Experimental alternative
As we have moved on from STAN, all dependencies are managable from python. As an experimental feature (no guarantees, no support) we added an init_script file to the country_folder.
In order to set up a cluster, you will have to follow these instructions:
- copy the init_script.sh to databricks
- create a cluster based on Runtime 15.4 LTS
- add the following environment variables to your cluster:
ARTIFACTORY_USER={{secrets/uapc-prj-kv-secret-scope/ArtifactoryTechUserName}} \
ARTIFACTORY_API_KEY={{secrets/uapc-prj-kv-secret-scope/ArtifactoryTechUserApiKey}}
- add init_script.sh under init_scripts

### 2. Copy files from country folder to your own repo
First create an own git repository in Azure DevOps if not already done. Clone your new repo locally. Then copy the files from the country folder from this repository into
your own repo and place it at **root level**. It should look like this: <br/>
|_ azure_pipelines/ <br/>
|_ config/ <br/>
|_ sql/ <br/>
|_ dockerfile  <br/>
|_ run_pipeline_on_databricks.py       <br/>
|_ ...   <br/>
Push the changes to the remote repo and then clone your repo into your databricks workspace.

_Be aware, that your project needs a valid pyproject.toml and a compatible poetry.lock file to have the pipelines working as intended._

### 3. Change yaml files to fit your country/conditions

The yaml-files in azure-pipelines need to be adapted to your own workspace. Therefore, make the following changes:
- set projectId (e.g. cdspse)
- set projectCountry (most repos have the xx-prefix nowadays, but over time there were multiple naming standards)
- set databricksWorkspaceUrl of each stage to your own databricks workspace
- check if the pattern of ARTIFACTORY_NAME (line 104 in docker_build.yaml) matches the name of your docker repo (best to check on jfrog)

### 4. Set up docker repository and create docker image

The docker repository for your workspace (in case it does not yet exist), has to be ordered via an NSR.

After receiving access to your own docker repo you can build the necessary docker image (databricks runtime).

Steps:
1. prepare pipeline (ADO -> pipelines -> New Pipeline -> Azure Git Repo -> Your Repo -> Existing YAML file -> azure_pipelines/docker_build.yaml)
2. run the pipeline on a reasonable tag (either a number or semver are reasonable choices)

In case you have problems or receive errors, which you cannot solve yourself reach out to the promoai-asset-team (see authors section in pyproject.toml)

### 5. Set up databricks files/repo

To run the promoai tasks on databricks there are two ways

a) Import your repo to databricks and run from there using the run_pipeline_on_databricks notebook.

b) Create a deployed folder on databricks using the deploy_databricks_resources-pipeline. In the shared workspace it creates a folder promoai/$branch_name that contains
all relevant files.

Steps:
1. prepare pipeline (ADO -> pipelines -> New Pipeline -> Azure Git Repo -> Your Repo -> Existing YAML file -> azure_pipelines/deploy_databricks_resources.yaml)
2. run pipeline on chosen Stage

### 6. Create a Cluster on Databricks
- Create a cluster: DB Runtime = 14.3 LTS, Node type = Standard_DS14_v2 (112 GB Memory, 16 Cores). This big cluster is only needed for training and inference of the bayesian model (i.e., pipelines 'Promo' and 'PromoPredictions'). For all other pipelines, please create clone it and adjust the node type to a general purpose node with 14GB of Memory and 4 Cores to avoid unnecessary cloud costs.
- Under "Advanced Options" set the following:
   - Spark -> Environment variables (Adjust to your workspace and country): CACHE_PATH=/dbfs/FileStore/cache
                                     PYARROW_IGNORE_TIMEZONE=1
                                     MOUNT_POINT=/dbfs/mnt/${STORAGE_CONTAINER_NAME}
                                     STORAGE_CONTAINER_NAME=promoai
                                     FLATFILE_PATH=/dbfs/mnt/promoai/input
                                     BASE_PATH=/Workspace/Users/eric_henri.fischer@lidl.com/BG.country_folder.promoAI
                                     SQL_PATH=/Workspace/Users/eric_henri.fischer@lidl.com/BG.country_folder.promoAI/sql
                                     MODULES_TO_LOAD_CONFIG_FROM=promoai
                                     DATA_PATH=/dbfs/mnt/promoai/data
                                     country_code_iso=BG
   - Docker -> Tick "Use your own Docker container" -> Set your own Docker image URL (e.g., schwarzit-xx-sit-uapc-cdspbg-docker-local.jfrog.io/uapc-cdspbg-dbr_with_stan:0.1.5 )
     - Authentification: set to "Username and password"
     - Username: Artifactory technical user (e.g., t-do-s-uapc-cdspbg)
     - Password: ArtifactoryTechUserApiKey (-> take from Azure Key Vault)
- Start the cluster

### 7. Test Docker Image
- Create a new notebook and check the version of the promoai package that is pre-installed in the docker image you just
created with the azure pipeline. It should be the newest version avaiable on [jfrog](https://schwarzit.jfrog.io/ui/repos/tree/Properties/xx-sit-uapc-cop-pypi-local/promoai):
```rb
import promoai
from importlib.metadata import version
print(version("promoai"))
```

### 8. Adjust PromoAI Asset to your own country

#### General config adjustments
- adjust general configs:
	- config/clusters.yml
	- config/data_manager.yml
	- config/pipelines/Pipeline.yml
	- if necessary config/pipelines/PromoPotential.yml (if stores are not open on all days of the week)
    - optional: config/jobs.yml: adjust this to automate retraining (e.g., every week)

#### APT preprocessing adjustments
Adjust APT preprocessing. You can run the pipeline also without adjusting it, but you won't get meaningful predictions
without adjustments to the APT preprocessing. Some possible changes are already provided by the use of the config (config/pipelines/ProcessApt.yml). In other cases the
AptPreProcess-Pipelines must be extended ([example sweden](https://dev.azure.com/schwarzit/_git/schwarzit.uapc-cdspse?path=/src/process_apt/process_apt_se.py)). Feel free to extend the options by contributing a PR.

Current config options include:
- remove_row_entries_where_column_is_non_nullable (removes entries with null values in essential columns ["item_number", "valid_from", "discount_price"])
- filter_discount_price_zero (filters promotions that have a promo price of 0)
- filter_unit_prognosis_at_least_one (ensures that "CAMPAIGN_AMOUNT" is bigger 1)
- campaigns_type_to_exclude (regex-like campaign names that should be removed)
- value added tax rate
- date input format
- from-to dates for apt data
- regex conditions for binary features


#### Psychological Threshold Adjustment
- Adjust psychological prices config/pipelines/Promo.yml: 10 means that the feature will be true if the non promo price was at least 10 but the promo price is below 10 of your national currency.

#### Adjustments in Promo.yml
If you receive a critical warning executing the 'Promo' pipeline in promo.py/promo_model.py saying: <br>
_There are productcategories detected in {IN_OUT} that are not present in {ASSORTMENT}._  <br>
Then you need to adjust "category_to_pool_with_other_category" in "config/pipelines/Promo.yml". To do this, you need to take a look at the dataframe used for model training:
- Check if all unique values in the CATEGORY_2 column for In & Out items also appear in the unique values for assortment items
- if no --> all product categories only appearing in In & Out must be pooled with product categories from Assortment

Example:
-  _Frischfisch_ only appears in In & Out articles and must therefore be pooled with a Assortment category
- In the model _Frischfisch_ is then treated in the same as way _Geflügel/Fleisch_. Therefore, the categories should always be pooled with the category to which a similar price elasticity is expected
- Pooling is necessary because it is difficult to calculate price elasticities for In & Out only categories as we do not have standard prices for them

### 9. Train your model
Define the train end date as environment variable like this: ``` TRAIN_DATE="2024-11-20" ```. If not defined, monday of last week will be chosen as cutoff. Execute the 'run_pipeline.py' script with pipelines=['Promo'] as an argument. This will execute all tasks upstream of
the dependency graph of the promo pipeline. As of 04.12.24, this is: ItemInfo, ProcessApt, PromoPotential,
Preprocessing, BaselineDemandModel, Promo, PromoPredictions. To visualize the dependency graph, you can use the 'create_dependency_graph'
method from 'infrastructure_api.task_utils'.

### 10. Predict with your model
Execute the 'run_pipeline.py' script with pipelines=['PromoPredictions'] as an argument.


# Contribute to the PromoAI package
Everyone can contribute to promoai in the following way:
- Clone this repository to databricks or your laptop. Add your configs to root level to make the promoai code executable
with your country. </br> _Tip: it is much easier to develop in a complex code base on a laptop in your IDE than on databricks. So if possible, set it up on your local machine. Keep in mind that the Stan package only works on unix machines (on a windows computer you can use WSL). The ProcessApt pipeline should be executed on databricks. So copy the output from the azure blob storage to /data/<date>/apt_promo_extract.parquet on your local machine._
- create a new local branch (e.g., feature/my-new-feature). If applicable, develop a test using pytest for your new feature (e.g., tests/promoai/test_my_new_feature.py). Then develop the feature until your test succeeds.
- push your new branch to the remote repo
- open a PR and add one of the authors of PromoAI as approver

# Optional: Setup on local machine
To make development easier, it makes sense to setup the pipeline locally. Note that as long as the Stan package is used for the bayesian model, a unix environment is required to train and predict a model. You can setup the pipeline as follows.
1. Clone repo (either your own repo if you just want to execute the pipeline or this repo if you want to contribute to
the promoai package)
2. Copy country folder to root just like on databricks.
3. Make sure you have the correct python version installed according to pyproject.toml. If not, install from  https://www.python.org/
4. Install [poetry](https://confluence.schwarz/display/AN/Poetry) if not already done.
5. **Add jfrog credentials in poetry configuration** to install packages from our general schwarz repo and cop repo.
Replace USERNAME and PASSWORD by jfrog username and password, which you create in [Jfrog UI](https://schwarzit.jfrog.io/ui/packages). Username is your windows/mac user and password is the API key that you obtain as follows: "welcome, <user>" -> "edit profile "-> "Generate an Identity Token"
```
poetry config http-basic.jfrog-cop USERNAME
```
You will be prompted for your PASSWORD afterwards.
```
poetry config http-basic.jfrog USERNAME
```
You will be prompted for your PASSWORD afterwards.

- **Potential issue:**
If you receive an error message that the password cannot be saved in the keyring, the following steps will probably help you:
  - run ```python -c "import keyring.util.platform_; print(keyring.util.platform_.config_root())"```
  - If not already existing: create a folder "python_keyring" in the path that was displayed in the previous step (probably: */Users/username/.config/python_keyring*)
  - create a file "keyring.cfg" in that folder and put the following content in:

```
[backend]
default-keyring=keyring.backends.fail.Keyring
```
Now your poetry config should contain your credentials. You can verify that by running 'poetry config' and opening the displayed {path}/auth.toml

6. Check conda config
If you have anaconda installed on your laptop, make sure its base env is not activated by default to prevent interferences with venv:

```
conda config --set auto_activate_base false
```

7. Create and activate a virtual environment
 Make sure you use the correct python version interpreter for this step as the python version in the venv will be the
same.
```
/opt/homebrew/opt/python@3.10/bin/pydoc3.10 -m venv .venv
source .venv/bin/activate
```

8. Install dependencies:
```
pip install -U pip
poetry config virtualenvs.create false  # since we already created the virtual env ourselves
poetry install
pre-commit install
```

9. Adjust the environment variables in .env example file provided in this repo (azure, snowflake, databricks, jfrog)
   - azure IDs, azure secret and snowflake credentials can be accessed from azure portal in the key vault
   - [jfrog](https://schwarzit.jfrog.io/ui/login/): ARTIFACTORY_USER is your windows/mac user and the ARTIFACTORY_API_KEY can you obtain as follows: "welcome, <user>" -> "edit profile "-> "Generate an Identity Token"


# FAQ

## What is the Output of the PromoAI Asset?
The last Pipeline in the Asset is 'PromoPredictions' and its outputs are the two dataframes 'future_apt_predictions.parquet' and 'historical_promo_predictions.parquet'. They contain the predictions for the specified promotion on national level together with additional data such as promotion characteristics. In general, each pipeline such as Preprocessing, Promo, or PromoPredictions has its own output which is saved to the specified 'data' folder location accoring to the env variables (on databricks, that usually is your mounted Azure Project Storage Container 'PromoAI/data/<TRAIN_DATE>'. On local machine, this usually is '/data/<TRAIN_DATE>').

## Where are outputs saved?
The inputs and outputs of each pipeline are defined in the definition of the pipeline class. If the "run_pipeline" method contains a return value, such as ```return {"item_info": df, "active_item_info": active}```), then these will be saved in the data/<latest_date> folder. This functionality is abstracted by the Data Manager from the infrastructure-utils package. The location of your data folder is either in your 'promoai' container in azure blob storage or locally in your project root directory, depending on the configuration.

## What happens in the pipeline?
That depends on which pipelines you scheduled for execution in the run_pipelines notebook. In general, the pipeline collects data from the APT datastore container, sales and item data from snowflake, and inflation data from the external Eurostat API. After processing, it trains a hiererchical bayesian model to estimate the uplift of a promotion as well as a baseline model for a non-promo sales estimate (NeuralProphet).

## On which granularities do we predict?
The demand is predicted on promotion level for the whole country.

## Are articles supported that do not have historical promotions?
Yes. Due to the hierarchical architecture of the bayesian model, a general elasticity is used in that case to predict demand.

## Can I visualize the dependencies of all the pipelines?
Yes! You can use the 'create_dependency_graph' method from 'infrastructure_api.task_utils' for that.

## How to add a new binary feature?
Go to config/pipelines/Promo.yml and add them to the list of binary features and add priors for mean/variance

## What if promotions span over more than one calendar week?
As of January, 23rd, this feature is currently in preview and will be released soon.


# Misc

The package name `promoai` conflicts with another package of the same name on PyPI. As long as the version number of this package is higher, it will take precedence. If the other package is updated to a higher version in the future, please ensure to update this package's version accordingly.
