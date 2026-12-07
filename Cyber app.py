def render_project_a():
    if st.button("← Back to Dashboard"):
        st.session_state.active_project = None
        st.rerun()

    st.markdown(
        """
        <div class="soft-header">
            <h1>PROJECT A — ASL Sign Language Classifier</h1>
            <p>Deep learning sign language classification application</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.components.v1.iframe(PROJECT_A_URL, height=780, scrolling=True)
