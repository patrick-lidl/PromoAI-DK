import unittest
from datetime import datetime
from unittest.mock import patch
import logging
from unittest.mock import Mock, patch

import pandas as pd

from promoai.promo_model import PromoModel
from promoai.constants import ASSORTMENT, IN_OUT

class TestGetCategoryIndicesInOutToDrop(unittest.TestCase):

    def setUp(self):  #  mock_create_mappings
        # Create minimal PromoModel instance with required attributes
        self.model = PromoModel(
            stan_settings={},
            priors={},
            prior_mean_by_feature={},
            prior_std_by_feature={},
            binary_features=[],
            exponential_decay=0.0,
            psychological_thresholds=[],
            value_to_round_to=0.0,
            promo_potential_purchases_curve_by_category_days=pd.DataFrame(),
            non_promo_price_in_out=pd.DataFrame()
        )

        # Create the mock mapping DataFrame
        self.mock_category_mapping = pd.DataFrame({
            'CATEGORY_2': ['TiKo', 'Kühlung', 'Food TS', 'Frischbrot / Hot Convenience',
                          'Frischfisch', 'Geflügel/Fleisch', 'Obst & Gemьse'],
            'CATEGORY_2_ENCODED': [7, 5, 1, 2, 3, 4, 6]
        }, index=[0, 47, 59, 322, 2108, 3172, 34937])

    def test_get_category_indices_assort_has_unique_cat(self):
        """
        Test the get_category_indices_inout_to_drop method when there are product categories
        detected in ASSORTMENT ('Obst & Gemьse') that are not present in IN_OUT.
        """
        # Create test input DataFrame
        input_data = {
            'CATEGORY_1': ['ASSORTMENT', 'IN_OUT', 'ASSORTMENT', 'IN_OUT'],
            'CATEGORY_2': ['TiKo', 'TiKo', 'Obst & Gemьse', 'TiKo'],
            'DATE': [datetime.now()] * 4,
            'SRC_ORIG_ITEM_NR': [f'item_{i}' for i in range(4)],
            'OBSERVATION': [i for i in range(4)]
        }
        input_df = pd.DataFrame(input_data)

        # Mock the entire create_all_mappings method
        with patch.object(self.model, 'create_all_mappings', return_value={'CATEGORY_2': self.mock_category_mapping}):
            # Call the method
            result = self.model.get_category_indices_inout_to_drop(input_df)

            # Assert that we get the expected index (5, corresponding to Obst & Gemьse's encoded value - 1)
            self.assertEqual(result, [5])  # 6 - 1 = 5

            # Verify that appropriate info log was generated
            with self.assertLogs(level='INFO') as log:
                self.model.get_category_indices_inout_to_drop(input_df)
                self.assertTrue(
                    any(f"There are product categories detected in {ASSORTMENT} that are not present in {IN_OUT}" in msg
                        for msg in log.output))

    def test_get_category_indices_inout_has_unique_cat(self):
        """
        Test the get_category_indices_inout_to_drop method when there are product categories
        detected in IN_OUT ('Obst & Gemьse') that are not present in ASSORTMENT.
        """
        # Create test input DataFrame
        input_data = {
            'CATEGORY_1': ['ASSORTMENT', 'ASSORTMENT', 'IN_OUT', 'IN_OUT'],
            'CATEGORY_2': ['TiKo', 'TiKo', 'Obst & Gemьse', 'TiKo'],
            'DATE': [datetime.now()] * 4,
            'SRC_ORIG_ITEM_NR': [f'item_{i}' for i in range(4)],
            'OBSERVATION': [i for i in range(4)]
        }
        input_df = pd.DataFrame(input_data)

        # Mock the entire create_all_mappings method
        with patch.object(self.model, 'create_all_mappings', return_value={'CATEGORY_2': self.mock_category_mapping}):
            # Call the method
            result = self.model.get_category_indices_inout_to_drop(input_df)

            # Assert that we get the expected return value (should be [] )
            self.assertEqual(result, [])

            # Verify that appropriate info log was generated
            with self.assertLogs(level='CRITICAL') as log:
                self.model.get_category_indices_inout_to_drop(input_df)
                self.assertTrue(
                    any(f"There are product categories detected in {IN_OUT} that are not present in {ASSORTMENT}." in msg
                        for msg in log.output))


    def test_get_category_indices_both_have_unique_cat(self):
        """
        Test the get_category_indices_inout_to_drop method when there are product categories
        detected in IN_OUT ('Obst & Gemьse') that are not present in ASSORTMENT.
        """
        # Create test input DataFrame
        input_data = {
            'CATEGORY_1': ['ASSORTMENT', 'ASSORTMENT', 'IN_OUT', 'IN_OUT'],
            'CATEGORY_2': ['TiKo', 'Food TS', 'Obst & Gemьse', 'TiKo'],
            'DATE': [datetime.now()] * 4,
            'SRC_ORIG_ITEM_NR': [f'item_{i}' for i in range(4)],
            'OBSERVATION': [i for i in range(4)]
        }
        input_df = pd.DataFrame(input_data)

        # Mock the entire create_all_mappings method
        with patch.object(self.model, 'create_all_mappings', return_value={'CATEGORY_2': self.mock_category_mapping}):
            # Call the method
            result = self.model.get_category_indices_inout_to_drop(input_df)

            # Return value should be 0 as 'Food TS' is unique to ASSORTMENT and its index is 0 (i.e., 1 - 1) in the
            # mapping dict
            self.assertEqual(result, [0])

            # Verify that appropriate info log was generated
            with self.assertLogs(level='CRITICAL') as log:
                self.model.get_category_indices_inout_to_drop(input_df)
                self.assertTrue(
                    any(f"There are product categories detected in {IN_OUT} that are not present in {ASSORTMENT}." in msg
                        for msg in log.output))

            # Verify that appropriate critical log was generated
            with self.assertLogs(level='INFO') as log:
                self.model.get_category_indices_inout_to_drop(input_df)
                self.assertTrue(
                    any(f"There are product categories detected in {ASSORTMENT} that are not present in {IN_OUT}." in msg
                        for msg in log.output))
if __name__ == '__main__':
    unittest.main()
