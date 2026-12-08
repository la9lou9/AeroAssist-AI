import unittest
from src.transformer.slots_v3 import prepare

CONTEXT = '''HAND BAGGAGE
Your hand baggage allowance and weight restrictions depend on the cabin in which you are traveling.
| Class | Allowance | Maximum weight |
|---|---|---|
| Business | 2 Pieces | 10 kg (overall weight) |
| Economy | 1 Piece | 8 Kg |
To be accepted in the cabin, your piece must measure no more than 115 cm (length + width + height), including handles, side pockets, and wheels.'''
Q = 'قداش نجم نهز معايا من كيلو في الكابينة؟'
ANSWER = 'في الكلاس économique الوزن المسموح في الكابينة هو [ECON_WEIGHT] كيلو. في Business الوزن المسموح هو [BIZ_WEIGHT] كيلو بالمجموع.'

class TestSlotsV3(unittest.TestCase):
    def test_actual_section(self):
        p=prepare(Q,CONTEXT)
        self.assertEqual(p.required,('[ECON_WEIGHT]','[BIZ_WEIGHT]'))
        self.assertIn('8 كيلو',p.restore(ANSWER))
        self.assertIn('10 كيلو',p.restore(ANSWER))
    def test_dynamic_unseen_value(self):
        p=prepare(Q,CONTEXT.replace('8 Kg','13 Kg').replace('10 kg','17 kg'))
        self.assertIn('13 كيلو',p.restore(ANSWER))
        self.assertIn('17 كيلو',p.restore(ANSWER))
    def test_duplicate_numeric_roles(self):
        p=prepare(Q,CONTEXT.replace('8 Kg','10 Kg'))
        self.assertEqual(p.mapping['[ECON_WEIGHT]'],p.mapping['[BIZ_WEIGHT]'])
        self.assertEqual(p.target(p.restore(ANSWER)),ANSWER)
    def test_swapped_fields(self):
        with self.assertRaises(ValueError): prepare(Q,CONTEXT).restore(ANSWER.replace('ECON_WEIGHT','TEMP').replace('BIZ_WEIGHT','ECON_WEIGHT').replace('TEMP','BIZ_WEIGHT'))
    def test_wrong_number(self):
        with self.assertRaises(ValueError): prepare(Q,CONTEXT).restore(ANSWER.replace('[ECON_WEIGHT]','5'))
    def test_wrong_basis(self):
        with self.assertRaises(ValueError): prepare(Q,CONTEXT).restore(ANSWER.replace('بالمجموع','لكل فاليزة'))
    def test_dimension(self):
        p=prepare('شنوة القياسات القصوى متاع باقاج الكابينة؟',CONTEXT)
        self.assertEqual(p.required,('[DIMENSIONS]',))
        self.assertEqual(p.restore('القياسات القصوى [DIMENSIONS] صنتيمتر.'),'القياسات القصوى 115 صنتيمتر.')
    def test_generic_id_and_time(self):
        p=prepare('وين نركب في الفول DX9876؟','Flight DX9876 departs from gate B14.')
        a='الفول DX9876 الباب B14.'
        self.assertEqual(p.restore(p.target(a)),a)
        with self.assertRaises(ValueError):p.restore('الفول DX9877 الباب B14.')
    def test_unknown_slot(self):
        with self.assertRaises(ValueError):prepare(Q,CONTEXT).restore('الوزن [VALUE_AA] كيلو.')
    def test_missing(self):
        p=prepare('قداش وزن الباقاج في الكابينة في classe économique؟',CONTEXT.replace('8 Kg','Not specified'))
        self.assertEqual(p.required,())
        self.assertEqual(p.restore('ما عنديش الوزن المسموح في الكابينة.'),'ما عنديش الوزن المسموح في الكابينة.')
    def test_normalized_prose(self):
        c='Economy class passengers may carry 1 cabin bag weighing up to 8 kg.\nBusiness class passengers may carry 2 cabin bags with a combined maximum weight of 10 kg.\nThe maximum dimensions of each cabin bag are 115 cm (length + width + height).'
        self.assertIn('8 كيلو',prepare(Q,c).restore(ANSWER))

if __name__=='__main__':unittest.main()
