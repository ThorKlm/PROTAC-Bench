"""Protein-family assignments for the LOTO-eligible targets, keyed by UniProt
accession. Used by the leave-one-family-out fold builder."""

FAMILY_MAP = {}

for t in ['P24941', 'P11802', 'P49336', 'P00533', 'P08581', 'P15056',
          'P06239', 'Q02750', 'P36888', 'P33981', 'P30530', 'Q08881',
          'Q16539', 'Q06187', 'Q07889', 'P36897', 'Q13422', 'P50750',
          'P49840', 'Q14004', 'Q5S007', 'Q9UM73', 'Q9NYV4', 'Q96SW2']:
    FAMILY_MAP[t] = 'Kinase'

for t in ['O60885', 'P25440', 'Q15059', 'Q9NWZ3', 'O60674', 'O60760']:
    FAMILY_MAP[t] = 'Bromodomain'

for t in ['O15379', 'Q9BY41', 'Q9UBN7']:
    FAMILY_MAP[t] = 'HDAC'

for t in ['P10275', 'P03372']:
    FAMILY_MAP[t] = 'Nuclear_receptor'

for t in ['P51531', 'P51532', 'P51531/P51532']:
    FAMILY_MAP[t] = 'SMARCA'

for t in ['Q92793', 'Q09472', 'Q92793/Q09472']:
    FAMILY_MAP[t] = 'HAT_CBP_p300'

for t in ['P01116', 'P01116/P04049', 'P01116/Q07889']:
    FAMILY_MAP[t] = 'RAS'

for t in ['P18031', 'Q06124', 'P17706']:
    FAMILY_MAP[t] = 'Phosphatase'

FAMILY_MAP['P14902'] = 'IDO1'
FAMILY_MAP['P09874'] = 'PARP'
FAMILY_MAP['P10636'] = 'Tau'
FAMILY_MAP['P37840'] = 'Synuclein'
FAMILY_MAP['P40763'] = 'STAT'
FAMILY_MAP['P40337'] = 'E3_ligase'
FAMILY_MAP['P98170'] = 'IAP'
FAMILY_MAP['P43490'] = 'NAMPT'
FAMILY_MAP['P11474'] = 'Steroid_enzyme'
FAMILY_MAP['P15170'] = 'Translation_factor'
FAMILY_MAP['P36969'] = 'GPX4'
FAMILY_MAP['Q92918'] = 'HCFC1'
FAMILY_MAP['Q93009'] = 'DUB'
FAMILY_MAP['O75530'] = 'PRC2'

# kinase and bromodomain accession sets, derived once from FAMILY_MAP and imported everywhere.
KINASE_TARGETS = frozenset(t for t, f in FAMILY_MAP.items() if f == 'Kinase')
BROMO_TARGETS = frozenset(t for t, f in FAMILY_MAP.items() if f == 'Bromodomain')
