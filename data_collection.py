import tkinter as tk
from tkinter import ttk, simpledialog
import time
import json
import math
import os
import random
from datetime import datetime
from collections import deque
import numpy as np


VERSAO_COLETOR = 3
PASTA_SAIDA = 'captcha_data_f'

PAUSA_ENTRE_SESSOES_MS = 100

LARGURA_PAINEL, ALTURA_PAINEL = 400, 250
MARGEM_PAINEL = 20


def _escala_dpi():
    try:
        import ctypes
        return ctypes.windll.shcore.GetScaleFactorForDevice(0)
    except Exception:
        return None


class Captcha:
    def __init__(self, root, usuario=None, pasta_saida=PASTA_SAIDA):
        self.root = root
        self.root.title("Behavioral CAPTCHA")
        self.root.configure(bg='#f0f0f0')
        self.pasta_saida = pasta_saida

        self.session_data = self._nova_sessao(session_user=[])

        name = usuario if usuario is not None else simpledialog.askstring(
            title="Identificação",
            prompt="Digite seu nome e último sobrenome:",
            parent=self.root
        )
        if name is None:
            self.session_data["session_user"].append("UNKNOWN")
        else:
            self.session_data["session_user"].append(name.strip().upper())

        print(self.session_data["session_user"])

        self.root.attributes('-fullscreen', True)
        self.root.bind('<Escape>', lambda event: self.root.quit())
        self.root.update()

        self.start_time = time.time()
        self.last_position = None
        self.last_time = time.time()
        self.is_tracking = True
        self.checkbox_checked = False
        self.posicao_pressionada = None
        self.sessions_count = 1

        self.recent_positions = deque(maxlen=6)

        self.setup_ui()

        print("CAPTCHA initialized | CAPTCHA iniciado")

    def _nova_sessao(self, session_user):
        return {
            'session_id': datetime.now().strftime('%Y%m%d_%H%M%S_%f'),
            'collector_version': VERSAO_COLETOR,
            'pause_between_sessions_ms': PAUSA_ENTRE_SESSOES_MS,
            'session_user': session_user,
            'mouse_movements': [],
            'timestamps': [],
            'velocities': [],
            'accelerations': [],
            'click_data': {},
            'total_time': 0,
            'distance_traveled': 0
        }

    def _posicao_na_janela(self, event):
        return (event.x_root - self.root.winfo_rootx(),
                event.y_root - self.root.winfo_rooty())

    def _posicao_aleatoria_painel(self):
        win_w = self.root.winfo_width()
        win_h = self.root.winfo_height()

        min_x = LARGURA_PAINEL // 2 + MARGEM_PAINEL
        min_y = ALTURA_PAINEL // 2 + MARGEM_PAINEL
        max_x = max(min_x, win_w - LARGURA_PAINEL // 2 - MARGEM_PAINEL)
        max_y = max(min_y, win_h - ALTURA_PAINEL // 2 - MARGEM_PAINEL)

        return random.randint(min_x, max_x), random.randint(min_y, max_y)

    def _registrar_geometria(self):
        self.root.update_idletasks()

        root_x = self.root.winfo_rootx()
        root_y = self.root.winfo_rooty()
        cb_x = self.checkbox.winfo_rootx() - root_x
        cb_y = self.checkbox.winfo_rooty() - root_y
        cb_w = self.checkbox.winfo_width()
        cb_h = self.checkbox.winfo_height()

        self.session_data['window_size'] = {
            'width': self.root.winfo_width(),
            'height': self.root.winfo_height()
        }
        self.session_data['screen_size'] = {
            'width': self.root.winfo_screenwidth(),
            'height': self.root.winfo_screenheight()
        }
        self.session_data['window_origin'] = {'x': root_x, 'y': root_y}
        self.session_data['dpi_scale'] = _escala_dpi()
        self.session_data['target'] = {
            'x': cb_x,
            'y': cb_y,
            'width': cb_w,
            'height': cb_h,
            'center_x': cb_x + cb_w / 2,
            'center_y': cb_y + cb_h / 2
        }

    def setup_ui(self):
        for widget in self.root.winfo_children():
            widget.destroy()

        panel_x, panel_y = self._posicao_aleatoria_painel()
        main_frame = tk.Frame(self.root, bg='#ffffff', relief=tk.RAISED, borderwidth=2)
        main_frame.place(x=panel_x, y=panel_y, anchor='center', width=LARGURA_PAINEL, height=ALTURA_PAINEL)

        title_label = tk.Label(
            main_frame,
            text="Verifique se é humano",
            font=('Arial', 14, 'bold'),
            bg='#ffffff',
            fg='#333333'
        )
        title_label.pack(pady=20)

        checkbox_frame = tk.Frame(main_frame, bg='#ffffff', relief=tk.GROOVE, borderwidth=2)
        checkbox_frame.pack(pady=30, padx=40, fill='x')

        self.checkbox_var = tk.BooleanVar()
        self.checkbox = tk.Checkbutton(
            checkbox_frame,
            variable=self.checkbox_var,
            bg='#ffffff',
            activebackground='#ffffff',
            highlightthickness=0,
            padx=0,
            pady=0,
            command=self.on_checkbox_click,
            cursor='hand2'
        )
        self.checkbox.pack(side='left', padx=(10, 0), pady=15)
        self.checkbox.bind('<ButtonPress-1>', self.ao_pressionar_checkbox)

        checkbox_texto = tk.Label(
            checkbox_frame,
            text="Autenticação",
            font=('Arial', 12),
            bg='#ffffff'
        )
        checkbox_texto.pack(side='left', padx=(4, 0))

        caminho_icone = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'trabalho_f', 'raposa_f.png')
        if os.path.exists(caminho_icone):
            self.imagem_icone = tk.PhotoImage(file=caminho_icone)
            icon_label = tk.Label(checkbox_frame, image=self.imagem_icone, bg='#ffffff')
        else:
            icon_label = tk.Label(checkbox_frame, text="🦊", font=('Arial', 24), bg='#ffffff')
        icon_label.pack(side='right', padx=10)

        self.status_label = tk.Label(
            main_frame,
            text="Mova seu mouse e clique na checkbox para verificar sua autenticidade",
            font=('Arial', 9),
            bg='#ffffff',
            fg='#666666'
        )
        self.status_label.pack(pady=10)

        self.counter_label = tk.Label(
            main_frame,
            text=f"Sessão {self.sessions_count} · Movimentos: 0",
            font=('Arial', 8),
            bg='#ffffff',
            fg='#999999'
        )
        self.counter_label.pack(pady=2)

        self._registrar_geometria()

        self.root.bind('<Motion>', self.track_mouse_movement)


    def track_mouse_movement(self, event):
        if not self.is_tracking:
            return

        current_time = time.time()
        current_pos = self._posicao_na_janela(event)

        self.session_data['mouse_movements'].append({
            'x': current_pos[0],
            'y': current_pos[1],
            'time_offset': current_time - self.start_time
        })
        self.session_data['timestamps'].append(current_time)

        self.counter_label.config(
            text=f"Sessão {self.sessions_count} · "
                 f"Movimentos: {len(self.session_data['mouse_movements'])}"
        )

        if self.last_position is None:
            self.last_position = current_pos
            self.last_time = current_time
            self.recent_positions.append((current_pos, current_time))
            return

        dx = current_pos[0] - self.last_position[0]
        dy = current_pos[1] - self.last_position[1]
        distance = math.sqrt(dx**2 + dy**2)
        self.session_data['distance_traveled'] += distance

        time_delta = current_time - self.last_time
        if time_delta > 0:
            velocity = distance / time_delta
            self.session_data['velocities'].append(velocity)

            self.recent_positions.append((current_pos, current_time))
            if len(self.recent_positions) >= 3:
                acceleration = self.calculate_acceleration()
                self.session_data['accelerations'].append(acceleration)

        self.last_position = current_pos
        self.last_time = current_time

    def calculate_acceleration(self):
        if len(self.recent_positions) < 3:
            return 0

        positions = list(self.recent_positions)

        try:
            time_diff_1 = positions[1][1] - positions[0][1]
            time_diff_2 = positions[2][1] - positions[1][1]

            if time_diff_1 == 0 or time_diff_2 == 0:
                return 0

            v1_x = (positions[1][0][0] - positions[0][0][0]) / time_diff_1
            v1_y = (positions[1][0][1] - positions[0][0][1]) / time_diff_1
            v1 = math.sqrt(v1_x**2 + v1_y**2)

            v2_x = (positions[2][0][0] - positions[1][0][0]) / time_diff_2
            v2_y = (positions[2][0][1] - positions[1][0][1]) / time_diff_2
            v2 = math.sqrt(v2_x**2 + v2_y**2)

            time_delta = positions[2][1] - positions[1][1]
            if time_delta > 0:
                return (v2 - v1) / time_delta
        except Exception:
            pass

        return 0


    def ao_pressionar_checkbox(self, event):
        self.posicao_pressionada = self._posicao_na_janela(event)
        self.instante_pressionado = time.time()

    def on_checkbox_click(self):
        print("Checkbox clicked!")

        if not self.checkbox_checked and self.checkbox_var.get():
            self.checkbox_checked = True
            self.is_tracking = False
            click_time = self.instante_pressionado if self.posicao_pressionada else time.time()
            click_position = self.posicao_pressionada or self.last_position or (0, 0)

            self.session_data['click_data'] = {
                'time_to_click': click_time - self.start_time,
                'click_position': click_position,
                'click_timestamp': click_time
            }
            self.session_data['total_time'] = click_time - self.start_time

            print("Session data captured | Dados da sessão capturados")

            self.submit_data()

        elif not self.checkbox_var.get():
            self.checkbox_checked = False
            self.status_label.config(
                text="Por favor, verifique o checkbox novamente", fg='#ff6666'
            )
            self.is_tracking = True


    def submit_data(self):
        self._separar_eventos_apos_clique()

        if len(self.session_data['mouse_movements']) < 5:
            self.status_label.config(
                text="Movimento insuficiente: mova o mouse e clique de novo", fg='#ff6666'
            )
            self.checkbox_var.set(False)
            self.checkbox_checked = False
            self.posicao_pressionada = None
            self.is_tracking = True
            return

        os.makedirs(self.pasta_saida, exist_ok=True)

        self.session_data['metrics'] = self.calculate_metrics()

        name = self.session_data['session_user'][0].replace(' ', '_')
        filename = (
            f"{self.pasta_saida}/session_{self.session_data['session_id']}_{name}.json"
        )
        with open(filename, 'w') as f:
            json.dump(self.session_data, f, indent=2)
        self.ao_salvar_sessao(filename)

        print(f"\nData saved to: {filename}")

        self.status_label.config(
            text=f"Sessão {self.sessions_count} salva - a próxima começa em instantes", fg='#4CAF50'
        )
        self.checkbox.config(state='disabled')
        self.sessions_count += 1
        self.root.after(PAUSA_ENTRE_SESSOES_MS, self.reset_session)

    def ao_salvar_sessao(self, arquivo):
        pass

    def _separar_eventos_apos_clique(self):
        instante_clique = self.session_data['click_data']['click_timestamp']
        timestamps = self.session_data['timestamps']
        corte = sum(1 for t in timestamps if t <= instante_clique)

        movimentos = self.session_data['mouse_movements']
        self.session_data['movements_after_click'] = [
            dict(m, timestamp=t) for m, t in zip(movimentos[corte:], timestamps[corte:])
        ]
        self.session_data['mouse_movements'] = movimentos[:corte]
        self.session_data['timestamps'] = timestamps[:corte]

        pontos = self.session_data['mouse_movements']
        self.session_data['distance_traveled'] = sum(
            math.hypot(pontos[i]['x'] - pontos[i - 1]['x'], pontos[i]['y'] - pontos[i - 1]['y'])
            for i in range(1, len(pontos))
        )

    def calculate_metrics(self):
        velocities = self.session_data['velocities']
        accelerations = self.session_data['accelerations']

        return {
            'total_time': self.session_data['total_time'],
            'num_movements': len(self.session_data['mouse_movements']),
            'total_distance': self.session_data['distance_traveled'],
            'avg_velocity': np.mean(velocities) if velocities else 0,
            'max_velocity': np.max(velocities) if velocities else 0,
            'avg_acceleration': np.mean(accelerations) if accelerations else 0,
            'max_acceleration': np.max(accelerations) if accelerations else 0,
            'time_to_click': self.session_data['click_data'].get('time_to_click', 0)
        }

    def reset_session(self):
        print("Starting new session...")

        self.checkbox_checked = False
        self.is_tracking = True
        self.posicao_pressionada = None
        self.start_time = time.time()
        self.last_position = None
        self.last_time = time.time()
        self.recent_positions.clear()

        self.session_data = self._nova_sessao(
            session_user=self.session_data["session_user"]
        )

        self.setup_ui()


if __name__ == "__main__":
    print("CAPTCHA - Data Collection | Registro de Dados")
    print("\nStarting application... | Iniciando aplicação...\n")

    root = tk.Tk()
    app = Captcha(root)
    root.mainloop()

    print(
        f"\nApplication closed. Check the '{PASTA_SAIDA}' folder for saved sessions. | "
        f"Aplicação fechada, registros salvos em '{PASTA_SAIDA}'"
    )
