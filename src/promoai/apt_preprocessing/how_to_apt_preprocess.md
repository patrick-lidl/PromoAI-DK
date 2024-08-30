# This is a small guide how to adept this pipeline

Create a new version of your country-specific apt-preprocessing:
- make a new py-file in this folder
- create a new AptPreprocessor-class by inheriting from AptPreProcessorBase
- add your country-specific transformations
- create a new COLUMNS_OF_INTEREST-object to select and rename all necessaary columns
- adjust the class variables of ProcessApt (in process_apt.py) according to your needs
