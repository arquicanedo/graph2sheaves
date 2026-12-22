"""Redraws the README figures: uv run python figures/make_figures.py"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use('Agg')

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE.parent))
from sheaves import Sheaf, section_from_text
from sheaves_drawing import text_layout

FLY = ['fly like a butterfly', 'airplanes that fly', 'fly fishing', 'fly away home',
       'fly ash in concrete', 'when sparks fly', 'lets fly a kite', 'learn to fly helicopters']

RED, GREEN, BLUE, PURPLE, ORANGE = '#ec4647', '#008a17', '#257de0', '#6a4ce2', '#f47230'
METRO = [
    ('red', RED, 'Jurong-East Bishan Newton Dhoby-Ghaut City-Hall Raffles-Place Marina-Bay'),
    ('green', GREEN, 'Jurong-East Buona-Vista Outram-Park Raffles-Place City-Hall Bugis Paya-Lebar Tanah-Merah '
                     'Expo Changi-Airport'),
    ('green2', GREEN, 'Tanah-Merah Tampines'),
    ('blue', BLUE, 'Botanic-Gardens Newton Little-India Bugis Promenade Bayfront Chinatown McPherson Tampines Expo'),
    ('purple', PURPLE, 'Serangoon Little-India Dhoby-Ghaut Chinatown Outram-Park HarbourFront'),
    ('orange', ORANGE, 'Marina-Bay Bayfront Promenade Paya-Lebar McPherson Serangoon Bishan Botanic-Gardens '
                       'Buona-Vista HarbourFront Marina-Bay'),
    ('orange2', ORANGE, 'Dhoby-Ghaut Promenade'),
]
# A schematic, loosely based on where the stations are
STATIONS = {
    'Jurong-East': (0, 5.1), 'Bishan': (2.1, 6.3), 'Buona-Vista': (.5, 3.1), 'Newton': (3, 5),
    'Serangoon': (4.6, 6.6), 'Botanic-Gardens': (1.2, 4.9), 'Dhoby-Ghaut': (4.7, 3.9), 'Little-India': (4.9, 5.3),
    'City-Hall': (5.6, 2), 'Chinatown': (4, 2.4), 'Promenade': (7.1, 2.5), 'Raffles-Place': (3.4, 1),
    'Bugis': (6.5, 3.7), 'Marina-Bay': (3.4, 0), 'Outram-Park': (2.5, 2.4), 'Bayfront': (5.8, 1),
    'HarbourFront': (1.2, 1.3), 'Paya-Lebar': (8.2, 3.9), 'Tanah-Merah': (9.9, 4.9), 'McPherson': (6.4, 5.2),
    'Expo': (10.3, 6.5), 'Tampines': (8.4, 6.2), 'Changi-Airport': (12, 7.4),
}


def sheaf_of(texts):
    sheaf = Sheaf()
    sheaf.add_sections_from(map(section_from_text, texts))
    return sheaf


def save(ax, name):
    ax.figure.savefig(HERE / name, dpi=130, bbox_inches='tight', facecolor='white')


if __name__ == '__main__':
    fly = sheaf_of(FLY)
    save(fly.draw_stacked(pos=text_layout(fly), names=FLY), 'sheaf_text_fly.png')
    names, colors, lines = zip(*METRO)
    metro = sheaf_of(lines)
    save(metro.draw_flat(STATIONS, names, colors), 'sheaf_singapore_metro.png')
