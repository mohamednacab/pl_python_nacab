import argparse
import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import linprog

class OptimisateurOleicole:
    """Optimiseur de production pour une coopérative oléicole."""

    def __init__(self, profits=None, A=None, b=None):
        self.produits = ['x1 (Extra)', 'x2 (Vierge)', 'x3 (Aromatisée)']
        self.profits = np.array(
            profits if profits is not None else [5000, 3500, 7000],
            dtype=float
        )

        self.A = np.array(
            A if A is not None else [
                [2.0, 1.0, 2.5],  # Olives
                [1.0, 1.0, 1.0],  # Transformation
                [1.0, 0.0, 2.0],  # Main-d'œuvre
            ],
            dtype=float
        )

        self.b = np.array(
            b if b is not None else [100, 80, 60],
            dtype=float
        )
        self.contraintes = ['Olives', 'Transformation', 'Main-d'œuvre']

        if self.A.shape != (3, 3) or self.b.shape != (3,):
            raise ValueError(
                'Les dimensions de A et b doivent être (3,3) et (3,), '
                'respectivement.'
            )

    def afficher_tableau_initial(self):
        """Affiche le tableau initial du simplexe."""
        colonnes = ['Z', 'x1', 'x2', 'x3', 'e1', 'e2', 'e3', 'RHS']
        data = [
            [1, -5000, -3500, -7000, 0, 0, 0, 0],
            [0, 2.0, 1.0, 2.5, 1, 0, 0, 100],
            [0, 1.0, 1.0, 1.0, 0, 1, 0, 80],
            [0, 1.0, 0.0, 2.0, 0, 0, 1, 60],
        ]
        lignes = ['Z', 'e1 (Olives)', 'e2 (Machines)', 'e3 (Main-d'œuvre)']

        print('
' + '=' * 80)
        print(' ITÉRATION 0 : TABLEAU INITIAL DU SIMPLEXE '.center(80))
        print('=' * 80)

        format_col = '{:>14}'
        header = format_col.format('') + ''.join(
            format_col.format(col) for col in colonnes
        )
        print(header)
        print('-' * len(header))

        for nom, ligne in zip(lignes, data):
            print(format_col.format(nom) + ''.join(
                format_col.format(x) for x in ligne
            ))

    def resoudre(self):
        """Résout le problème de programmation linéaire."""
        result = linprog(-self.profits, A_ub=self.A, b_ub=self.b, method='highs')
        return result

    def afficher_resultats(self, result):
        """Affiche les résultats et la saturation des ressources."""
        if not result.success:
            print('
Erreur : optimisation échouée.')
            print(result.message)
            return

        print('
' + '=' * 80)
        print(' RÉSULTATS DE L'OPTIMISATION FINALE '.center(80))
        print('=' * 80)
        print(f'Profit maximal hebdomadaire : {abs(result.fun):,.2f} DH')

        for produit, quantite in zip(self.produits, result.x):
            print(f' - {produit:<15} : {quantite:8.2f} tonnes')

        print('
Analyse de saturation des ressources :')
        for nom, reste in zip(self.contraintes, result.slack):
            etat = 'SATURÉE' if reste <= 1e-6 else f'DISPONIBLE (reste : {reste:.2f})'
            print(f' - {nom:<15} : {etat}')

    def tracer_graphique_2d(self, save_path=None):
        """Trace une coupe 2D simplifiée pour x1 et x2 en fixant x3 = 0."""
        x1 = np.linspace(0, max(self.b) * 1.2, 400)
        c1 = np.maximum(0, self.b[0] - 2 * x1)
        c2 = np.maximum(0, self.b[1] - x1)
        c3 = np.maximum(0, self.b[2] - x1)
        feasible = np.minimum(np.minimum(c1, c2), c3)

        plt.figure(figsize=(10, 6))
        plt.plot(x1, c1, label='Olives (2 x1 + x2 ≤ 100)', color='blue')
        plt.plot(x1, c2, label='Transformation (x1 + x2 ≤ 80)', color='green')
        plt.plot(x1, c3, label='Main-d'œuvre (x1 ≤ 60)', color='red', linestyle='--')
        plt.fill_between(x1, 0, feasible, color='skyblue', alpha=0.4, label='Coupe réalisable (x3=0)')

        optimum = self.resoudre()
        if optimum.success:
            plt.scatter(optimum.x[0], optimum.x[1], color='black', s=100, zorder=5,
                        label=f'Projection opt. ({optimum.x[0]:.2f}, {optimum.x[1]:.2f})')
            plt.annotate('Projection de la solution optimale',
                         xy=(optimum.x[0], optimum.x[1]), xytext=(optimum.x[0] + 2, optimum.x[1] + 5),
                         arrowprops=dict(arrowstyle='->', color='black'))

        plt.title('Région réalisable - Coopérative Oléicole (coupe x3=0)')
        plt.xlabel('x1 (Extra) - tonnes')
        plt.ylabel('x2 (Vierge) - tonnes')
        plt.xlim(0, max(self.b) * 1.1)
        plt.ylim(0, max(self.b) * 1.1)
        plt.grid(True, alpha=0.3)
        plt.legend()

        if save_path:
            plt.savefig(save_path, bbox_inches='tight')
            print(f'Graphique sauvegardé dans : {save_path}')
            plt.close()
        else:
            plt.show()

def main():
    parser = argparse.ArgumentParser(description='Optimisation coopérative oléicole')
    parser.add_argument('--save-plot', help='Chemin de sauvegarde du graphique (PNG)')
    args = parser.parse_args()

    coop = OptimisateurOleicole()
    coop.afficher_tableau_initial()
    resultat = coop.resoudre()
    coop.afficher_resultats(resultat)
    coop.tracer_graphique_2d(save_path=args.save_plot)

if __name__ == '__main__':
    main()
