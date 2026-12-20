import random
import pygame

# 1. Initialisation
pygame.init()
ecran = pygame.display.set_mode((400, 500))
horloge = pygame.time.Clock()
police = pygame.font.SysFont(None, 36)

# Création du joueur (bleu) et de l'ennemi (rouge)
joueur = pygame.Rect(180, 440, 40, 40)
ennemi = pygame.Rect(random.randint(0, 360), 0, 40, 40)
score = 0

# 2. Boucle de jeu
en_cours = True
while en_cours:
  for event in pygame.event.get():
    if event.type == pygame.QUIT:
      en_cours = False

  # Déplacement du joueur
  touches = pygame.key.get_pressed()
  if touches[pygame.K_LEFT] and joueur.x > 0:
    joueur.x -= 6
  if touches[pygame.K_RIGHT] and joueur.x < 360:
    joueur.x += 6

  # Mouvement de l'ennemi
  ennemi.y += 5 + (score * 0.3)  # Accélère avec le score
  if ennemi.y > 500:
    ennemi.y = 0
    ennemi.x = random.randint(0, 360)
    score += 1  # +1 point par bloc évité

  # 3. Collision (Game Over)
  if joueur.colliderect(ennemi):
    print(f"Perdu ! Score final : {score}")
    en_cours = False

  # 4. Affichage
  ecran.fill((30, 30, 30))
  pygame.draw.rect(ecran, (50, 150, 255), joueur)
  pygame.draw.rect(ecran, (255, 70, 70), ennemi)

  texte_score = police.render(f"Score : {score}", True, (255, 255, 255))
  ecran.blit(texte_score, (10, 10))

  pygame.display.flip()
  horloge.tick(60)

pygame.quit()
