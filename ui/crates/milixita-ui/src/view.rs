//! Vistas `iced 0.14` en español puro y tema oscuro sobrio para `milixita-ui`.

use iced::alignment::Vertical;
use iced::widget::{
    button, checkbox, column, container, mouse_area, pick_list, progress_bar, row, rule,
    scrollable, space, text, text_input, toggler,
};
use iced::{Background, Border, Color, Element, Length, Theme};
use milixita_proto::{FactCategory, VocalStyleId, VoiceState};

use crate::Message;
use crate::state::{
    AppState, CategoryFilterOption, ChatAuthor, TabId, WsConnectionStatus, db_to_meter_ratio,
    fsm_code, task_status_label_es,
};

/// Renderiza la interfaz completa de `milixita-ui`.
pub fn render(state: &AppState) -> Element<'_, Message> {
    let top = view_top_bar(state);

    let center_content = column![
        view_notice_banner(state),
        view_tabs_bar(state),
        view_active_tab(state),
    ]
    .spacing(10)
    .width(Length::Fill)
    .height(Length::Fill);

    let main_area = row![
        container(center_content)
            .width(Length::FillPortion(3))
            .height(Length::Fill)
            .padding(12)
            .style(panel_style),
        view_sidebar(state),
    ]
    .spacing(12)
    .width(Length::Fill)
    .height(Length::Fill);

    container(
        column![top, main_area]
            .spacing(12)
            .width(Length::Fill)
            .height(Length::Fill),
    )
    .padding(12)
    .width(Length::Fill)
    .height(Length::Fill)
    .into()
}

fn view_top_bar(state: &AppState) -> Element<'_, Message> {
    let fsm_badge = container(
        row![
            text(fsm_code(state.fsm_state)).size(13),
            text("·").size(13),
            text(state.fsm_state.display_name_es()).size(13),
        ]
        .spacing(6)
        .align_y(Vertical::Center),
    )
    .padding([6, 12])
    .style(move |_theme: &Theme| fsm_badge_style(state.fsm_state));

    let ws_color = match state.ws_status {
        WsConnectionStatus::Conectado => Color::from_rgb(0.42, 0.85, 0.62),
        WsConnectionStatus::Conectando => Color::from_rgb(0.95, 0.78, 0.36),
        WsConnectionStatus::Desconectado | WsConnectionStatus::Reconectando { .. } => {
            Color::from_rgb(0.94, 0.45, 0.45)
        }
    };

    let status_col = column![
        text(format!("WS: {}", state.ws_status.label_es()))
            .size(12)
            .color(ws_color),
        text(state.audio_status.label_es()).size(12),
    ]
    .spacing(2);

    let mic_ratio = db_to_meter_ratio(state.mic_rms_db);
    let audio_meters = column![
        row![
            text("Mic").size(11),
            progress_bar(0.0..=1.0, mic_ratio).length(110).girth(8),
            text(format!("{:.0} dBFS", state.mic_rms_db)).size(11),
        ]
        .spacing(6)
        .align_y(Vertical::Center),
        text(format!(
            "VAD: {:.0}% · Buffer salida: {} ms",
            state.vad_prob * 100.0,
            state.out_buffer_ms
        ))
        .size(11),
    ]
    .spacing(4);

    let telemetry = view_health_summary(state);

    let mut controls = row![
        button("Detener (Esc)")
            .padding([8, 14])
            .style(button::danger)
            .on_press(Message::BargeInPressed),
    ]
    .spacing(8)
    .align_y(Vertical::Center);

    if state.privacy.ptt_mode {
        let ptt_label = if state.ptt_pressed {
            "PTT · Hablando (soltar)"
        } else {
            "PTT · Pulsar para hablar"
        };
        let ptt_active = state.ptt_pressed;
        let ptt_btn = mouse_area(container(text(ptt_label).size(13)).padding([8, 14]).style(
            move |theme: &Theme| {
                let palette = theme.extended_palette();
                container::Style {
                    background: Some(Background::Color(if ptt_active {
                        palette.success.strong.color
                    } else {
                        palette.primary.strong.color
                    })),
                    text_color: Some(Color::WHITE),
                    border: Border {
                        radius: 6.0.into(),
                        width: 1.0,
                        color: palette.background.strong.color,
                    },
                    ..container::Style::default()
                }
            },
        ))
        .on_press(Message::PttPressed)
        .on_release(Message::PttReleased)
        .on_exit(Message::PttCancelled);

        controls = controls.push(ptt_btn);
    }

    container(
        row![
            fsm_badge,
            rule::vertical(1),
            status_col,
            rule::vertical(1),
            audio_meters,
            rule::vertical(1),
            telemetry,
            space::horizontal(),
            controls,
        ]
        .spacing(12)
        .align_y(Vertical::Center),
    )
    .width(Length::Fill)
    .padding(10)
    .style(panel_style)
    .into()
}

fn view_health_summary(state: &AppState) -> Element<'_, Message> {
    let Some(h) = &state.health else {
        return column![
            text("VRAM / RAM: esperando telemetría...").size(12),
            text(format!("Perfil: {}", state.vram_profile)).size(11),
        ]
        .spacing(2)
        .into();
    };

    let vram_text = match (h.vram_used_mib, h.vram_total_mib) {
        (Some(used), total) if total > 0 => format!("VRAM: {used} / {total} MiB"),
        (Some(used), _) => format!("VRAM: {used} MiB"),
        (None, total) if total > 0 => format!("VRAM: N/D / {total} MiB"),
        (None, _) => "VRAM: N/D (modo CPU/mock)".to_owned(),
    };

    let engines_text = format!(
        "RAM: {} MiB · LLM:{} STT:{} TTS:{}",
        h.ram_used_mib,
        ok_mark(h.llama_server_ok),
        ok_mark(h.stt_ok),
        ok_mark(h.tts_ok),
    );

    column![text(vram_text).size(12), text(engines_text).size(11)]
        .spacing(2)
        .into()
}

fn view_notice_banner(state: &AppState) -> Element<'_, Message> {
    let Some(notice) = &state.notice else {
        return space().height(0).into();
    };
    let is_error = notice.is_error;
    container(
        row![
            text(&notice.message).size(13),
            space::horizontal(),
            button("Cerrar")
                .padding([4, 10])
                .style(button::subtle)
                .on_press(Message::DismissNotice),
        ]
        .spacing(8)
        .align_y(Vertical::Center),
    )
    .width(Length::Fill)
    .padding([8, 12])
    .style(move |theme: &Theme| {
        if is_error {
            container::danger(theme)
        } else {
            container::warning(theme)
        }
    })
    .into()
}

fn view_tabs_bar(state: &AppState) -> Element<'_, Message> {
    let tabs = [
        (TabId::Conversacion, TabId::Conversacion.label().to_owned()),
        (
            TabId::Memoria,
            format!("{} ({})", TabId::Memoria.label(), state.memory_total),
        ),
        (
            TabId::Tareas,
            format!("{} ({})", TabId::Tareas.label(), state.tasks.len()),
        ),
    ];

    let mut bar = row![].spacing(8);
    for (tab, label) in tabs {
        let active = state.active_tab == tab;
        let btn = button(text(label).size(14))
            .padding([8, 16])
            .style(if active {
                button::primary
            } else {
                button::secondary
            })
            .on_press(Message::SelectTab(tab));
        bar = bar.push(btn);
    }

    row![bar, space::horizontal()]
        .align_y(Vertical::Center)
        .into()
}

fn view_active_tab(state: &AppState) -> Element<'_, Message> {
    match state.active_tab {
        TabId::Conversacion => view_conversation_tab(state),
        TabId::Memoria => view_memory_tab(state),
        TabId::Tareas => view_tasks_tab(state),
    }
}

fn view_conversation_tab(state: &AppState) -> Element<'_, Message> {
    let mut feed = column![].spacing(8).width(Length::Fill);

    if state.messages.is_empty()
        && state.streaming_assistant_text.is_empty()
        && state.partial_transcript.is_empty()
    {
        feed = feed.push(
            container(
                text(
                    "Sin mensajes todavía. Habla por el micrófono o escribe un mensaje en español.",
                )
                .size(14),
            )
            .padding(16)
            .width(Length::Fill)
            .style(card_style),
        );
    }

    for msg in &state.messages {
        let header = match (&msg.style, &msg.meta) {
            (Some(style), Some(meta)) => {
                format!(
                    "{} · {} · {}",
                    msg.author.label(),
                    style.display_name_es(),
                    meta
                )
            }
            (Some(style), None) => format!("{} · {}", msg.author.label(), style.display_name_es()),
            (None, Some(meta)) => format!("{} · {}", msg.author.label(), meta),
            (None, None) => msg.author.label().to_owned(),
        };

        let author = msg.author;
        let card = container(
            column![
                text(header).size(12).color(author_color(author)),
                text(&msg.text).size(15),
            ]
            .spacing(4),
        )
        .padding(10)
        .width(Length::Fill)
        .style(move |theme: &Theme| message_card_style(theme, author));

        feed = feed.push(card);
    }

    if !state.partial_transcript.is_empty() {
        feed = feed.push(
            container(
                column![
                    text("Tú (transcribiendo...)").size(12),
                    text(&state.partial_transcript).size(15),
                ]
                .spacing(4),
            )
            .padding(10)
            .width(Length::Fill)
            .style(card_style),
        );
    }

    if !state.streaming_assistant_text.is_empty() {
        feed = feed.push(
            container(
                column![
                    text(format!(
                        "Yuuki · {} (respondiendo...)",
                        state.vocal_style.display_name_es()
                    ))
                    .size(12)
                    .color(author_color(ChatAuthor::Asistente)),
                    text(&state.streaming_assistant_text).size(15),
                ]
                .spacing(4),
            )
            .padding(10)
            .width(Length::Fill)
            .style(move |theme: &Theme| message_card_style(theme, ChatAuthor::Asistente)),
        );
    }

    let history = scrollable(feed)
        .width(Length::Fill)
        .height(Length::Fill)
        .anchor_bottom();

    let composer = row![
        text_input(
            "Escribe un mensaje para Yuuki en español...",
            &state.chat_input
        )
        .on_input(Message::ChatInputChanged)
        .on_submit(Message::SendChatText)
        .padding(10)
        .width(Length::Fill),
        checkbox(state.speak_response)
            .label("Hablar")
            .on_toggle(Message::ToggleSpeakResponse),
        button("Enviar")
            .padding([10, 18])
            .style(button::primary)
            .on_press(Message::SendChatText),
    ]
    .spacing(10)
    .align_y(Vertical::Center);

    column![history, rule::horizontal(1), composer]
        .spacing(10)
        .width(Length::Fill)
        .height(Length::Fill)
        .into()
}

fn view_memory_tab(state: &AppState) -> Element<'_, Message> {
    let filters = row![
        text_input("Buscar hechos en memoria...", &state.memory_filter.query)
            .on_input(Message::MemoryQueryInputChanged)
            .on_submit(Message::RefreshMemory)
            .padding(8)
            .width(Length::FillPortion(2)),
        pick_list(
            &CategoryFilterOption::ALL[..],
            Some(state.memory_filter.category),
            Message::MemoryCategorySelected,
        )
        .width(Length::FillPortion(1)),
        checkbox(state.memory_filter.include_superseded)
            .label("Mostrar obsoletos")
            .on_toggle(Message::MemoryIncludeSupersededToggled),
        button("Actualizar")
            .padding([8, 14])
            .style(button::secondary)
            .on_press(Message::RefreshMemory),
    ]
    .spacing(8)
    .align_y(Vertical::Center);

    let mut list_col = column![].spacing(8).width(Length::Fill);
    if state.memory_facts.is_empty() {
        list_col = list_col.push(
            container(
                text("No hay hechos de memoria que coincidan con el filtro actual.").size(14),
            )
            .padding(14)
            .width(Length::Fill)
            .style(card_style),
        );
    }

    for fact in &state.memory_facts {
        let mut status_tags = Vec::new();
        if fact.superseded_by.is_some() {
            status_tags.push("Obsoleto");
        }
        if fact.is_deleted {
            status_tags.push("Eliminado");
        }
        let status_suffix = if status_tags.is_empty() {
            String::new()
        } else {
            format!(" · [{}]", status_tags.join(", "))
        };

        let header = format!(
            "#{} · {} · {} · conf {:.0}%{}",
            fact.id,
            fact.category.display_name_es(),
            fact.fact_key,
            fact.confidence * 100.0,
            status_suffix
        );

        let is_editing = state
            .memory_edit
            .as_ref()
            .is_some_and(|edit| edit.fact_id == fact.id);

        let body: Element<'_, Message> =
            if let (true, Some(edit)) = (is_editing, &state.memory_edit) {
                column![
                    text(header).size(12),
                    row![
                        text_input("Nuevo contenido del hecho...", &edit.content)
                            .on_input(Message::MemoryEditContentChanged)
                            .on_submit(Message::SaveMemoryEdit)
                            .padding(8)
                            .width(Length::FillPortion(3)),
                        pick_list(
                            &FactCategory::ALL[..],
                            Some(edit.category),
                            Message::MemoryEditCategoryChanged,
                        )
                        .width(Length::FillPortion(1)),
                    ]
                    .spacing(8),
                    row![
                        button("Guardar")
                            .padding([6, 12])
                            .style(button::primary)
                            .on_press(Message::SaveMemoryEdit),
                        button("Cancelar")
                            .padding([6, 12])
                            .style(button::secondary)
                            .on_press(Message::CancelMemoryEdit),
                    ]
                    .spacing(8),
                ]
                .spacing(6)
                .into()
            } else {
                row![
                    column![text(header).size(12), text(&fact.content).size(14)]
                        .spacing(4)
                        .width(Length::Fill),
                    row![
                        button("Corregir")
                            .padding([6, 12])
                            .style(button::secondary)
                            .on_press(Message::StartMemoryEdit(fact.id)),
                        button("Olvidar")
                            .padding([6, 12])
                            .style(button::danger)
                            .on_press(Message::DeleteMemoryFact(fact.id)),
                    ]
                    .spacing(6)
                    .align_y(Vertical::Center),
                ]
                .spacing(10)
                .align_y(Vertical::Center)
                .into()
            };

        list_col = list_col.push(
            container(body)
                .padding(10)
                .width(Length::Fill)
                .style(card_style),
        );
    }

    let facts_scroll = scrollable(list_col)
        .width(Length::Fill)
        .height(Length::Fill);

    let new_fact_form = container(
        column![
            text("Añadir hecho manual").size(14),
            row![
                text_input("Clave (ej. usuario.ciudad)", &state.new_fact.fact_key)
                    .on_input(Message::NewFactKeyChanged)
                    .padding(8)
                    .width(Length::FillPortion(2)),
                pick_list(
                    &FactCategory::ALL[..],
                    Some(state.new_fact.category),
                    Message::NewFactCategoryChanged,
                )
                .width(Length::FillPortion(1)),
            ]
            .spacing(8),
            row![
                text_input("Contenido del hecho en español...", &state.new_fact.content)
                    .on_input(Message::NewFactContentChanged)
                    .on_submit(Message::SubmitNewFact)
                    .padding(8)
                    .width(Length::Fill),
                button("Guardar hecho")
                    .padding([8, 14])
                    .style(button::primary)
                    .on_press(Message::SubmitNewFact),
            ]
            .spacing(8)
            .align_y(Vertical::Center),
        ]
        .spacing(8),
    )
    .padding(10)
    .width(Length::Fill)
    .style(card_style);

    column![filters, facts_scroll, new_fact_form]
        .spacing(10)
        .width(Length::Fill)
        .height(Length::Fill)
        .into()
}

fn view_tasks_tab(state: &AppState) -> Element<'_, Message> {
    let header = row![
        text("Tareas delegadas en segundo plano").size(16),
        space::horizontal(),
        checkbox(state.include_finished_tasks)
            .label("Incluir finalizadas")
            .on_toggle(Message::ToggleIncludeFinishedTasks),
        button("Actualizar")
            .padding([8, 14])
            .style(button::secondary)
            .on_press(Message::RefreshTasks),
    ]
    .spacing(10)
    .align_y(Vertical::Center);

    let mut list_col = column![].spacing(8).width(Length::Fill);
    if state.tasks.is_empty() {
        list_col = list_col.push(
            container(text("No hay tareas en segundo plano registradas.").size(14))
                .padding(14)
                .width(Length::Fill)
                .style(card_style),
        );
    }

    for task in &state.tasks {
        let can_cancel = task.status == "queued" || task.status == "running";
        let mut cancel_btn = button("Cancelar").padding([6, 12]).style(button::danger);
        if can_cancel {
            cancel_btn = cancel_btn.on_press(Message::CancelTask(task.task_id.clone()));
        }

        let mut card_col = column![
            row![
                column![
                    text(format!("{} ({})", task.title, task.agent_role)).size(15),
                    text(format!(
                        "Estado: {} · Paso: {}",
                        task_status_label_es(&task.status),
                        task.step_es
                    ))
                    .size(12),
                ]
                .spacing(2)
                .width(Length::Fill),
                cancel_btn,
            ]
            .spacing(10)
            .align_y(Vertical::Center),
            row![
                progress_bar(0.0..=100.0, f32::from(task.progress_pct))
                    .length(Length::Fill)
                    .girth(8),
                text(format!("{}%", task.progress_pct)).size(12),
            ]
            .spacing(8)
            .align_y(Vertical::Center),
        ]
        .spacing(6);

        if let Some(summary) = &task.summary_es
            && !summary.trim().is_empty()
        {
            card_col = card_col.push(text(format!("Resumen: {summary}")).size(13));
        }

        list_col = list_col.push(
            container(card_col)
                .padding(10)
                .width(Length::Fill)
                .style(card_style),
        );
    }

    column![
        header,
        scrollable(list_col)
            .width(Length::Fill)
            .height(Length::Fill)
    ]
    .spacing(10)
    .width(Length::Fill)
    .height(Length::Fill)
    .into()
}

fn view_sidebar(state: &AppState) -> Element<'_, Message> {
    let voice_card = container(
        column![
            text("Identidad vocal fija").size(15),
            container(
                column![
                    text("Yuuki · Español (identidad constante)").size(14),
                    text(format!("Perfil: {}", state.voice_identity)).size(11),
                ]
                .spacing(2),
            )
            .padding(8)
            .width(Length::Fill)
            .style(card_style),
            text("Estilo vocal en caliente").size(13),
            pick_list(
                &VocalStyleId::ALL[..],
                Some(state.vocal_style),
                Message::SelectVocalStyle,
            )
            .width(Length::Fill),
        ]
        .spacing(8),
    )
    .padding(12)
    .width(Length::Fill)
    .style(panel_style);

    let privacy_card = container(
        column![
            text("Controles de privacidad").size(15),
            toggler(state.privacy.mic_muted)
                .label("Mute micrófono")
                .on_toggle(Message::ToggleMicMuted)
                .width(Length::Fill),
            toggler(state.privacy.speaker_muted)
                .label("Mute altavoz")
                .on_toggle(Message::ToggleSpeakerMuted)
                .width(Length::Fill),
            toggler(state.privacy.ptt_mode)
                .label("Modo Push-to-Talk")
                .on_toggle(Message::TogglePttMode)
                .width(Length::Fill),
            toggler(state.privacy.headset_profile)
                .label("Perfil audífonos")
                .on_toggle(Message::ToggleHeadsetProfile)
                .width(Length::Fill),
            toggler(state.privacy.memory_capture_paused)
                .label("Pausar captura de memoria")
                .on_toggle(Message::ToggleMemoryCapturePaused)
                .width(Length::Fill),
            toggler(state.privacy.incognito_session)
                .label("Sesión incógnito")
                .on_toggle(Message::ToggleIncognitoSession)
                .width(Length::Fill),
        ]
        .spacing(10),
    )
    .padding(12)
    .width(Length::Fill)
    .style(panel_style);

    column![voice_card, privacy_card]
        .spacing(12)
        .width(300)
        .height(Length::Fill)
        .into()
}

fn ok_mark(ok: bool) -> &'static str {
    if ok { "OK" } else { "NO" }
}

fn author_color(author: ChatAuthor) -> Color {
    match author {
        ChatAuthor::Usuario => Color::from_rgb(0.49, 0.78, 0.98),
        ChatAuthor::Asistente => Color::from_rgb(0.55, 0.88, 0.68),
        ChatAuthor::Sistema => Color::from_rgb(0.95, 0.78, 0.42),
    }
}

fn panel_style(theme: &Theme) -> container::Style {
    let palette = theme.extended_palette();
    container::Style {
        background: Some(Background::Color(palette.background.weak.color)),
        border: Border {
            color: palette.background.strong.color,
            width: 1.0,
            radius: 8.0.into(),
        },
        ..container::Style::default()
    }
}

fn card_style(theme: &Theme) -> container::Style {
    let palette = theme.extended_palette();
    container::Style {
        background: Some(Background::Color(palette.background.base.color)),
        border: Border {
            color: palette.background.strong.color,
            width: 1.0,
            radius: 6.0.into(),
        },
        ..container::Style::default()
    }
}

fn message_card_style(theme: &Theme, author: ChatAuthor) -> container::Style {
    let palette = theme.extended_palette();
    let border_color = match author {
        ChatAuthor::Usuario => palette.primary.weak.color,
        ChatAuthor::Asistente => palette.success.weak.color,
        ChatAuthor::Sistema => palette.warning.weak.color,
    };
    container::Style {
        background: Some(Background::Color(palette.background.base.color)),
        border: Border {
            color: border_color,
            width: 1.0,
            radius: 6.0.into(),
        },
        ..container::Style::default()
    }
}

fn fsm_badge_style(state: VoiceState) -> container::Style {
    let bg = match state {
        VoiceState::Idle => Color::from_rgb(0.22, 0.25, 0.33),
        VoiceState::Listening => Color::from_rgb(0.14, 0.46, 0.35),
        VoiceState::Transcribing => Color::from_rgb(0.18, 0.40, 0.62),
        VoiceState::Thinking => Color::from_rgb(0.55, 0.42, 0.14),
        VoiceState::Speaking => Color::from_rgb(0.32, 0.28, 0.64),
        VoiceState::Interrupted => Color::from_rgb(0.62, 0.20, 0.22),
    };
    container::Style {
        background: Some(Background::Color(bg)),
        text_color: Some(Color::WHITE),
        border: Border {
            color: Color::from_rgba(1.0, 1.0, 1.0, 0.15),
            width: 1.0,
            radius: 14.0.into(),
        },
        ..container::Style::default()
    }
}
