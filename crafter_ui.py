"""Pygame window used to monitor a Crafter agent in real time."""

from __future__ import annotations


class CrafterWindow:
    WIDTH = 960
    HEIGHT = 640
    VIEW_SIZE = 640

    def __init__(self, fps: int) -> None:
        if fps <= 0:
            raise ValueError("fps must be greater than zero")

        import pygame

        pygame.init()
        pygame.display.set_caption("Crafter - Agent Monitor")
        self._pygame = pygame
        self._screen = pygame.display.set_mode((self.WIDTH, self.HEIGHT))
        self._clock = pygame.time.Clock()
        # Font(None, size) uses Pygame's bundled default font.  SysFont scans
        # the Windows font registry and Pygame 2.6.1 can crash when a registry
        # entry has a non-string value, so avoid that platform-specific path.
        self._font = pygame.font.Font(None, 24)
        self._small_font = pygame.font.Font(None, 19)
        self._fps = fps
        self.paused = False

    def process_events(self) -> bool:
        """Return False when the user requests that the run stop."""
        for event in self._pygame.event.get():
            if event.type == self._pygame.QUIT:
                return False
            if event.type == self._pygame.KEYDOWN:
                if event.key == self._pygame.K_ESCAPE:
                    return False
                if event.key == self._pygame.K_SPACE:
                    self.paused = not self.paused
        return True

    def draw(
        self,
        observation,
        *,
        step: int,
        max_steps: int,
        action: str,
        reward: float,
        total_reward: float,
        info: dict,
        finished: bool = False,
    ) -> None:
        pygame = self._pygame
        self._screen.fill((22, 25, 31))

        surface = pygame.surfarray.make_surface(observation.transpose((1, 0, 2)))
        surface = pygame.transform.scale(surface, (self.VIEW_SIZE, self.VIEW_SIZE))
        self._screen.blit(surface, (0, 0))

        inventory = info.get("inventory", {})
        achievements = {
            name: count
            for name, count in info.get("achievements", {}).items()
            if count > 0
        }
        status = "FINISHED" if finished else "PAUSED" if self.paused else "RUNNING"
        lines = [
            ("Crafter Agent", (110, 205, 255)),
            (f"Status: {status}", (255, 210, 90)),
            (f"Step: {step} / {max_steps}", (235, 235, 235)),
            (f"Action: {action}", (235, 235, 235)),
            (f"Reward: {reward:+.2f}", (235, 235, 235)),
            (f"Total reward: {total_reward:.2f}", (235, 235, 235)),
            ("", (235, 235, 235)),
            (f"Health: {inventory.get('health', '-')}", (255, 130, 130)),
            (f"Food: {inventory.get('food', '-')}", (170, 230, 130)),
            (f"Drink: {inventory.get('drink', '-')}", (130, 190, 255)),
            (f"Energy: {inventory.get('energy', '-')}", (255, 225, 130)),
            ("", (235, 235, 235)),
            (f"Achievements: {len(achievements)}", (205, 170, 255)),
        ]

        y = 22
        for line, color in lines:
            text = self._font.render(line, True, color)
            self._screen.blit(text, (660, y))
            y += 28

        for name, count in list(achievements.items())[-6:]:
            text = self._small_font.render(f"- {name}: {count}", True, (210, 210, 220))
            self._screen.blit(text, (660, y))
            y += 22

        controls = self._small_font.render(
            "SPACE pause/resume | ESC quit", True, (155, 160, 170)
        )
        self._screen.blit(controls, (660, self.HEIGHT - 30))
        pygame.display.flip()
        self._clock.tick(self._fps)

    def close(self) -> None:
        self._pygame.quit()
